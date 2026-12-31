"""Briefs for the generate bench: generic text prompts over a data-derived taxonomy (22 style groups, 18 subject groups), split into
a tuning set and a held-out set, plus six named gap clusters.

Groups and brief budgets come from `taxonomy.json` (`gtaxonomy.py`: Civitai prompt counts, game-asset floors, the gap corpus). A brief
is text (a subject phrase, a colour, a composition clause) plus a style phrase. The templates are generic: no franchise, no named
artist, nothing fitted to one subject. Recipes (engine, sampling, size, prompt wording) are chosen on the `tune` briefs only; the
`held` briefs use other nouns (round 2 drew a fresh held set; round 1's held briefs are kept as `held1` for a same-briefs
comparison) and are scored once, with the frozen recipe. `SPLIT_NOTE` says so in every report.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# The report and queue also import this module when run as standalone scripts.
ARTPIPE = str(Path(__file__).resolve().parents[4] / "tools/artpipe")
if ARTPIPE not in sys.path:
    sys.path.insert(0, ARTPIPE)

from drawing_defaults import KLEIN_WORDING  # noqa: E402

TAXONOMY = json.loads((Path(__file__).resolve().parent / "taxonomy.json").read_text())
STYLES = tuple(TAXONOMY["styles"])
SUBJECTS = tuple(TAXONOMY["subjects"])
COLOURS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")  # the hue names `gmetrics.HUES` measures
NO_COLOUR = ("line_art", "pencil_sketch", "ink_wash")  # colourless by their own style phrase: their briefs name no colour

# The style phrase goes in the step's `style` field (the supported way to name a style; nothing is added by default).
STYLE_TEXT = {
    "photoreal": "Photograph, natural lighting, realistic detail.",
    "dark_moody": "Dark moody lighting, low-key, deep shadows, dramatic contrast.",
    "painterly": "Painterly illustration, visible brush strokes.",
    "oil_painting": "Oil painting on canvas, thick impasto brush strokes, rich pigments.",
    "watercolor": "Watercolour painting, soft translucent washes, paper texture, bleeding edges.",
    "ink_wash": "Ink wash painting, sumi-e brush strokes, black ink on paper.",
    "pencil_sketch": "Pencil sketch, graphite shading, cross-hatching, on paper.",
    "line_art": "Black ink line art on white paper, no colour, no shading.",
    "comic_manga": "Comic book illustration, bold ink outlines, halftone dots, flat colours.",
    "cel_anime": "Cel-shaded anime illustration, clean outlines, flat colour fills.",
    "semi_real": "Semi-realistic digital painting, soft shading.",
    "chibi_cute": "Chibi style, super-deformed proportions, oversized head, cute, clean outlines.",
    "flat_vector": "Flat vector illustration, solid colour shapes, no gradients.",
    "toon_3d": "Stylised 3D render, toon shading, smooth materials.",
    "iso_lowpoly": "Isometric low-poly 3D render, flat-shaded facets, simple geometry.",
    "pixel_art": "Pixel art, low-resolution sprite look, limited palette.",
    "stained_glass": "Stained glass, bright translucent coloured pieces, thick dark lead lines.",
    "craft_clay": "Handmade clay and paper craft, plasticine texture, miniature diorama look.",
    "retro_vaporwave": "Retro synthwave, neon pink and cyan glow, 1980s aesthetic.",
    "surreal_abstract": "Surreal abstract art, dreamlike, bold unexpected shapes.",
    "typography_poster": "Graphic poster design, bold flat shapes, limited colour palette, screen-print look.",
    "pop_graphic": "Pop graphic print, bold black outlines, flat screen-print inks, tattoo flash and sticker look.",
}
assert set(STYLE_TEXT) == set(STYLES)

# Subjects drawn on a plain backdrop (so framing and backdrop checks apply) versus full-frame scenes; single-subject checks skip
# groups that hold several figures or scattered parts.
SCENES = ("environment", "building", "perspective")
ISOLATED = tuple(s for s in SUBJECTS if s not in SCENES)
MULTI = ("multi_character", "vfx", "sheet", "text_graphic")  # several parts by nature: no single-subject check
# Their noun is a role or a phrase that zero-shot SigLIP ranks poorly even on clean renders: that reading is advisory.
ROLE_SUBJECTS = ("human", "humanoid", "multi_character", "portrait")
NO_PROMPT_MATCH = ("text_graphic",)  # the noun is the word to draw: `gtext.py` reads it instead (`text_read`)
TALL, WIDE, SQUARE = (832, 1216), (1216, 832), (1024, 1024)
SIZES = {"human": TALL, "humanoid": TALL, "animal": SQUARE, "creature": SQUARE, "vehicle": WIDE, "building": WIDE, "prop": SQUARE,
         "food": SQUARE, "plant": SQUARE, "icon_ui": SQUARE, "vfx": SQUARE, "environment": WIDE, "multi_character": WIDE, "perspective": WIDE,
         "portrait": SQUARE, "text_graphic": WIDE, "pattern_symbol": SQUARE, "sheet": WIDE}
PATTERN_WORD = "seamless pattern"  # a pattern noun fills the frame (a scene); the other pattern_symbol nouns are single emblems on a backdrop
BACKDROP = "centred on a plain light background"
BACKDROP_DARK = "centred on a plain dark background"

_R1 = {
    "human": {"tune": ("knight", "gardener", "sailor", "baker", "scholar", "blacksmith", "musician", "explorer"),
              "held": ("pilot", "chef", "painter", "fisher", "miner", "nurse", "farmer", "monk")},
    "humanoid": {"tune": ("elf archer", "robot", "witch", "android", "forest spirit", "cyborg", "goblin", "angel"),
                 "held": ("orc warrior", "fairy", "vampire", "wizard", "skeleton", "centaur", "genie", "dwarf")},
    "animal": {"tune": ("fox", "owl", "horse", "rabbit", "wolf", "turtle", "deer", "cat"),
               "held": ("bear", "heron", "otter", "lion", "hedgehog", "dolphin", "squirrel", "penguin")},
    "creature": {"tune": ("dragon", "slime", "griffin", "stone golem", "kraken", "phoenix", "troll", "mimic chest"),
                 "held": ("wyvern", "unicorn", "sea serpent", "tree ent", "imp", "minotaur", "hydra", "fire elemental")},
    "vehicle": {"tune": ("sports car", "sailing ship", "steam locomotive", "hot air balloon", "motorcycle", "rocket", "submarine", "bicycle"),
                "held": ("helicopter", "tractor", "canoe", "school bus", "delivery van", "airship", "hover bike", "tram")},
    "building": {"tune": ("stone castle", "wooden cabin", "pagoda temple", "windmill", "clock tower", "farmhouse", "stone bridge", "observatory"),
                 "held": ("lighthouse", "cathedral", "treehouse", "greenhouse", "skyscraper", "fortress gate", "barn", "water mill")},
    "prop": {"tune": ("teapot", "lantern", "backpack", "guitar", "kettle", "helmet", "short sword", "treasure chest"),
             "held": ("umbrella", "chair", "camera", "bucket", "violin", "round shield", "potion bottle", "telescope")},
    "food": {"tune": ("layered cake", "bowl of ramen", "sushi platter", "croissant", "bowl of fruit", "burger", "ice cream cone", "loaf of bread"),
             "held": ("pizza", "stack of pancakes", "cup of coffee", "bowl of salad", "plate of dumplings", "cupcake", "sandwich", "pot of soup")},
    "plant": {"tune": ("sunflower", "oak tree", "cactus", "bonsai tree", "mushroom cluster", "fern", "rose bush", "lotus flower"),
              "held": ("tulip", "pine tree", "orchid", "bamboo", "potted succulent", "maple tree", "ivy vine", "daisy")},
    "icon_ui": {"tune": ("heart", "coin", "shield", "key", "gem", "star", "potion", "scroll"),
                "held": ("sword", "crown", "map", "flask", "bell", "gear", "lock", "trophy")},
    "vfx": {"tune": ("fire burst", "lightning bolt", "magic circle", "smoke puff", "water splash", "sparkle burst", "energy orb", "ice shards"),
            "held": ("explosion", "tornado", "healing glow", "shockwave ring", "poison cloud", "rain of embers", "light beam", "dust cloud")},
    "environment": {"tune": ("quiet harbour at dusk", "forest clearing", "mountain valley", "desert canyon",
                             "city street in rain", "lakeside meadow", "market square", "snowy hillside"),
                    "held": ("wheat field", "old library interior", "rocky coastline", "garden courtyard",
                             "train station platform", "bamboo grove", "cliffside lake", "apple orchard")},
    "multi_character": {"tune": ("two knights shaking hands", "a mother and child", "three musicians playing together",
                                 "two friends sharing an umbrella", "a pair of dancers", "two chefs cooking together",
                                 "a teacher and two students", "two travellers with backpacks"),
                        "held": ("two farmers carrying a basket", "a band of four adventurers", "two children flying a kite",
                                 "two sailors pulling a rope", "a doctor and a patient", "two monks sitting together",
                                 "three scholars reading", "two painters at easels")},
    "perspective": {"tune": ("a tall staircase seen from the bottom", "a long hallway in one-point perspective",
                             "a skyscraper seen from the street looking up", "a bridge disappearing into the distance",
                             "a tunnel seen from inside", "a spiral tower seen from below", "railway tracks running to the horizon",
                             "a cathedral nave looking up"),
                    "held": ("a circular courtyard seen from above", "a canyon seen from a cliff edge looking down",
                             "a row of columns in deep perspective", "a forest road in fisheye view", "a tall lighthouse seen from below",
                             "rooftops seen from a high angle", "a narrow alley with a strong vanishing point", "a library aisle in a wide-angle view")},
}

# Round 2: the tuning pool is round 1's tune and held nouns (all seen); the held pool is fresh, never rendered before round 2.
_HELD2 = {
    "human": ("firefighter", "librarian", "carpenter", "shepherd", "pirate", "astronaut", "beekeeper", "fisherwoman", "soldier", "tailor",
              "violinist", "skier", "lighthouse keeper", "pastry chef", "tennis player", "street vendor"),
    "humanoid": ("lizardfolk warrior", "satyr", "gnome tinkerer", "mermaid", "harpy", "ogre", "ghost", "scarecrow", "dark elf", "frost giant",
                 "cat person", "bird knight"),
    "animal": ("moose", "raccoon", "parrot", "tiger", "giraffe", "koala", "flamingo", "badger", "seal", "crow", "goat", "frog"),
    "creature": ("basilisk", "yeti", "manticore", "kelpie", "sandworm", "thunderbird", "werewolf", "gargoyle", "living armour", "moss beast",
                 "pegasus", "two-headed dragon"),
    "vehicle": ("pickup truck", "steamboat", "biplane", "armoured tank", "fire engine", "gondola", "go-kart", "rickshaw", "ambulance",
                "speedboat", "bulldozer", "monorail"),
    "building": ("pyramid", "igloo", "adobe house", "garden pavilion", "stone arch gate", "bell tower", "gazebo", "teahouse", "ruined chapel",
                 "castle keep", "stilt house", "mill house"),
    "prop": ("trumpet", "globe", "hourglass", "battle axe", "mug", "bow and quiver", "crystal ball", "spellbook", "pocket watch", "anvil",
             "scroll case", "candlestick"),
    "food": ("bowl of pasta", "donut", "taco", "roast chicken", "fruit tart", "bagel", "hot dog", "waffle", "bowl of curry", "cheese wheel",
             "apple pie", "slice of watermelon"),
    "plant": ("palm tree", "lavender", "willow tree", "venus flytrap", "pumpkin vine", "cherry blossom branch", "holly", "wheat stalks",
              "agave", "poppy", "fig tree", "moss-covered log"),
    "icon_ui": ("ring", "book", "anchor", "bomb", "horseshoe", "boot", "apple", "arrow", "skull", "mask", "hammer", "ticket"),
    "vfx": ("smoke ring", "spark shower", "frost burst", "acid splash", "wind swirl", "lava eruption", "portal swirl", "firefly cloud",
            "crimson slash", "petal storm", "stardust trail", "thunder strike"),
    "environment": ("foggy pine forest", "sunlit vineyard", "stone harbour town", "salt flats", "tropical beach", "autumn park", "frozen lake",
                    "terraced rice fields", "cobblestone square", "jungle river", "volcanic plain", "farm pond"),
    "multi_character": ("two hikers resting on rocks", "three children playing tag", "two fencers in a duel", "a couple dancing",
                        "two bakers kneading dough", "a shepherd and a dog", "two soldiers saluting", "three friends laughing together",
                        "two wizards casting a spell", "a father and son fishing", "two rowers in a boat", "a street band of three"),
    "perspective": ("a spiral staircase seen from above", "a skyscraper canyon street looking up", "a long corridor with doors on both sides",
                    "a pier extending into the sea", "a stack of floating islands seen from below", "a highway disappearing over a hill",
                    "a church ceiling seen from the floor", "a ladder going up into the clouds", "a bridge seen from underneath",
                    "a row of lanterns receding into the distance", "a tower seen from a bird's eye view", "a long table in one-point perspective"),
}
# Subjects new in round 2 (from the gap corpus): drawn fresh for both halves.
_NEW = {
    "portrait": {"tune": ("a young woman", "an old man", "a soldier in a helmet", "a child with freckles", "a woman with curly hair",
                          "a bearded man", "a nurse", "an elf with long ears", "a pilot in goggles", "a monk", "a queen", "a street musician"),
                 "held": ("a teenage boy", "an elderly woman", "a sailor", "a baker", "a witch with a pointed hat", "a knight without a helmet",
                          "a warrior woman", "a young prince", "a scientist in a lab coat", "a farmer in a straw hat", "a pirate captain",
                          "a gentle giant")},
    "text_graphic": {"tune": ("OPEN", "Harvest Moon", "GAME OVER", "Welcome", "Level Up", "Dragon Inn", "Home", "START", "Magic Shop",
                              "Treasure", "Summer", "Quest"),
                     "held": ("SALE", "Starlight", "Victory", "Deep Forest", "New Game", "Iron Gate", "Hello", "EXIT", "Night Market",
                              "Courage", "Winter", "Rise")},
    "pattern_symbol": {"tune": ("mandala", "celtic knot", "compass rose", "heraldic crest", "rune circle", "sun emblem", "geometric star",
                                "lotus ornament", "seamless pattern of leaves", "seamless pattern of stars", "seamless pattern of waves",
                                "seamless floral pattern"),
                       "held": ("triskelion", "winged emblem", "dragon crest", "snowflake ornament", "moon phase symbol", "sigil circle",
                                "seamless pattern of fish scales", "seamless pattern of hexagons", "seamless pattern of feathers",
                                "seamless pattern of mushrooms", "seamless pattern of clouds", "seamless pattern of diamonds")},
    "sheet": {"tune": ("a set of coin and gem icons in a grid", "a sheet of tree sprites", "a sprite sheet of an attack animation in four frames",
                       "a tileset of roof and wall pieces", "a turnaround sheet of a knight", "a set of six hand-drawn icons",
                       "a sheet of animal sprites", "a tileset of road pieces", "a sheet of furniture sprites", "a set of four weapon icons",
                       "a sprite sheet of a running character", "a sheet of cloud and sun icons"),
              "held": ("a sheet of flower sprites", "a tileset of cave floor and wall pieces", "a set of eight food icons in a grid",
                       "a sprite sheet of a swimming character", "a turnaround sheet of a robot", "a sheet of bridge and fence pieces",
                       "a set of six tool icons", "a sheet of boat sprites", "a tileset of snow and ice pieces",
                       "a sprite sheet of a crouching character", "a sheet of door and window pieces", "a set of four potion bottles")},
}
NOUNS = {k: {"tune": tuple(_R1[k]["tune"]) + tuple(_R1[k]["held"]), "held": _HELD2[k]} for k in _R1}
NOUNS.update(_NEW)

# Gap clusters (`taxonomy.json` `gap_clusters`): named briefs the grid would not reach. Each entry is (subject, noun); styles cycle.
CLUSTER_NOUNS = {
    "painterly_portrait": {"styles": ("painterly", "oil_painting", "semi_real"), "subject": "portrait",
        "tune": ("a woman with flowers woven into her hair", "an old fisherman with a weathered face", "a girl wearing face paint",
                 "a young man in a velvet coat", "an elderly woman in a headscarf", "a child holding a lantern"),
        "held": ("a queen wearing a jewelled crown", "a bearded sailor in a wool cap", "a dancer with a feathered headdress",
                 "a scholar with round glasses", "a bride with a lace veil", "a woman with autumn leaves in her hair")},
    "dark_fantasy": {"styles": ("dark_moody",), "subject": None,
        "tune": (("creature", "horned demon"), ("humanoid", "hooded wraith"), ("creature", "plague beast"),
                 ("humanoid", "undead knight in rusted armour"), ("human", "plague doctor in a long coat"), ("humanoid", "skeletal reaper")),
        "held": (("creature", "many-eyed abomination"), ("humanoid", "bone-crowned lich"), ("creature", "swamp horror with antlers"),
                 ("human", "gaunt inquisitor"), ("humanoid", "shadow assassin in a mask"), ("creature", "winged stone fiend"))},
    "east_asian_ink": {"styles": ("ink_wash",), "subject": None,
        "tune": (("animal", "crane standing in a marsh"), ("plant", "bamboo stalks"), ("building", "pagoda among misty mountains"),
                 ("environment", "misty mountains with a lone fishing boat"), ("animal", "koi carp"), ("plant", "plum blossom branch")),
        "held": (("animal", "tiger resting under a pine"), ("plant", "orchid beside a rock"), ("building", "mountain temple"),
                 ("environment", "river gorge with pine trees"), ("animal", "sparrow on a bamboo twig"), ("plant", "chrysanthemum"))},
    "game_sheet": {"styles": ("pixel_art", "flat_vector", "cel_anime", "iso_lowpoly"), "subject": "sheet",
        "tune": ("a tileset with grass, stone and water tiles", "a sprite sheet of a walking character in four frames",
                 "a set of six potion icons in a grid", "a character turnaround sheet with front, side and back views",
                 "a row of four terrain tiles", "an icon set of weapons"),
        "held": ("a tileset of dungeon floor and wall tiles", "a sprite sheet of a jumping character", "a set of eight inventory icons in a grid",
                 "a character expression sheet with four faces", "a set of building tiles", "a sheet of six fruit icons")},
    "mecha_cyborg": {"styles": ("semi_real", "toon_3d", "photoreal", "painterly"), "subject": "humanoid",
        "tune": ("a cyborg soldier with a metal arm", "a heavy armoured mech", "a chrome android", "a mecha pilot in a powered exosuit",
                 "a steampunk automaton", "a bipedal combat robot"),
        "held": ("a cyborg assassin with glowing eyes", "a giant walking mech", "an armoured space marine", "a robot with a human face",
                 "an exosuit engineer", "a mechanical samurai")},
    "typography": {"styles": ("typography_poster",), "subject": "text_graphic",
        "tune": ("Harvest Festival", "GAME START", "Bakery", "Moonlight", "Final Boss", "Open Road"),
        "held": ("Summer Sale", "Hero Wanted", "Night Owl", "Grand Opening", "Last Stand", "Wild West")},
}
assert set(NOUNS) == set(SUBJECTS)
SPLIT_NOTE = ("Recipes are chosen on the `tune` briefs. The `held` briefs use other subject nouns and are scored once with the frozen "
              "recipe; nothing was tuned on them.")


def _a(noun: str) -> str:
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def is_pattern(subject: str, noun: str) -> bool:
    return subject == "pattern_symbol" and noun.startswith(PATTERN_WORD)


def prompt(subject: str, noun: str, colour: str | None, dark: bool = False) -> str:
    bg = BACKDROP_DARK if dark else BACKDROP
    tone = f", with {colour} as the dominant colour" if colour else ""
    hue = f"{colour} " if colour else ""
    if subject == "human":
        look = f" dressed in {colour}" if colour else ""
        return f"A {noun}{look}, full body, standing, facing the viewer, {bg}."
    if subject == "humanoid":
        article = noun if noun.split()[0] in ("a", "an") else _a(noun)
        return f"{article.capitalize()}{', with a ' + colour + ' colour scheme' if colour else ''}, full body, facing the viewer, {bg}."
    if subject in ("animal", "creature"):
        return f"{_a(hue + noun).capitalize()}, full body, {bg}."
    if subject == "vehicle":
        return f"{_a(hue + noun).capitalize()}, side view, {bg}."
    if subject == "prop":
        return f"{_a(hue + noun).capitalize()}, {bg}."
    if subject in ("food", "plant"):
        return f"{_a(noun).capitalize()}{tone}, {bg}."
    if subject == "icon_ui":
        return f"A game inventory icon of {_a(noun)}{tone}, {bg}."
    if subject == "vfx":
        return f"A game visual effect: {noun}{tone}, {bg}."
    if subject == "multi_character":
        return f"{noun.capitalize()}{tone}, full figures, facing the viewer, {bg}."
    if subject == "perspective":
        return f"{noun.capitalize()}{tone}, extreme perspective with strong foreshortening, wide-angle lens."
    if subject == "portrait":
        article = noun if noun.split()[0] in ("a", "an") else _a(noun)
        return f"A head-and-shoulders portrait of {article}{tone}, facing the viewer, {bg}."
    if subject == "text_graphic":
        return f'The word "{noun}" as large, clear lettering{tone}, {bg}.'
    if subject == "pattern_symbol":
        if is_pattern(subject, noun):
            return f"A {noun}{tone}, filling the whole frame."
        return f"{_a(noun).capitalize()}{tone}, flat symmetrical design, {bg}."
    if subject == "sheet":
        return f"A game asset sheet: {noun}{tone}, neatly arranged, {bg}."
    return f"{_a(noun).capitalize()}{tone}, wide shot."


# Wording packs a recipe may add (`suite.RECIPES[...]["wording"]` = `tuned` or `tuned:<pack>`). A pack has a clause per subject (added to
# the prompt) and a stronger style phrase per style (used instead of STYLE_TEXT); a group a pack does not name is written exactly as
# before. The candidate packs `t1`, `t2` were tried on tuning briefs; `final` is the one the recipe `klein_tuned` and the retry recipe use.
PACKS: dict = {
    # chosen on the tuning briefs: a clause or style phrase enters only where it beat the plain wording by at least one brief (single + within)
    "final": KLEIN_WORDING,
    # candidates, written from the failure kinds of the first klein tuning pass (framed, plain_bg, grain, blur, single_subject)
    "t1": {"subject": {
        "vehicle": "Whole vehicle inside the frame with empty margin on every side.",
        "vfx": "Sharp crisp edges, clean smooth rendering, no blur, no noise.",
        "environment": "Clean smooth rendering, no film grain, no noise.",
        "icon_ui": "Sharp crisp edges, strong contrast with the backdrop.",
        "pattern_symbol": "Sharp crisp edges, strong contrast with the backdrop.",
        "portrait": "Plain smooth backdrop with no scenery.",
        "humanoid": "One solid connected figure, lit so the whole body is visible.",
        "sheet": "Neat grid, clear gaps between items, strong contrast with the backdrop."},
        "style": {
        "oil_painting": "Oil painting look, thick impasto brush strokes and rich pigments on the subject, with a smooth flat plain backdrop.",
        "retro_vaporwave": "Retro synthwave look, neon pink and cyan glow on the subject only, plain flat backdrop.",
        "dark_moody": "Dark moody lighting, low-key, deep shadows, dramatic contrast, a rim light keeps the whole subject visible."}},
    # t2 keeps the t1 clauses that helped on tuning briefs and adds stronger ones where briefs still failed every seed (backdrop and framing)
    "t2": {"subject": {
        "vehicle": "Whole vehicle inside the frame with empty margin on every side.",
        "vfx": "Sharp crisp edges, clean smooth rendering, no blur, no noise.",
        "environment": "Clean smooth rendering, no film grain, no noise.",
        "icon_ui": "Sharp crisp edges, strong contrast with the backdrop.",
        "pattern_symbol": "Sharp crisp edges, strong contrast with the backdrop.",
        "portrait": "Seamless plain smooth backdrop, nothing behind the sitter, no scenery.",
        "humanoid": "One solid connected figure, lit so the whole body is visible.",
        "sheet": "Neat grid, clear gaps between items, strong contrast with the backdrop.",
        "food": "Whole item inside the frame with empty margin on every side, plain smooth backdrop.",
        "plant": "Whole plant inside the frame with empty margin on every side, plain smooth backdrop."},
        "style": {
        "oil_painting": "Oil painting look with thick impasto brush strokes on the subject only; the background is one smooth flat colour with no canvas texture.",
        "retro_vaporwave": "Synthwave style with neon colours on the subject only; the background is one smooth flat colour, no grid, no sun, no glow behind.",
        "dark_moody": "Dark moody lighting, low-key, deep shadows, dramatic contrast, the subject lit brightly with strong separation from the dark backdrop.",
        "photoreal": "Photograph, natural lighting, realistic detail, seamless plain studio backdrop."}},
}


def explicit(brief: dict) -> str:
    """The `klein_exp` wording: say once that the subject is whole and uncropped."""
    if brief["subject"] in SCENES:
        return " A complete scene that fills the frame."
    if brief["subject"] in MULTI:
        return " Every figure or part fully visible and uncropped."
    return " A single subject, the whole subject visible and uncropped."


def tuned(brief: dict, pack: str = "final") -> str:
    """The pack's prompt clause for this brief's subject (empty when the pack names none)."""
    clause = PACKS.get(pack, {}).get("subject", {}).get(brief["subject"])
    return f" {clause}" if clause else ""


def tuned_style(brief: dict, pack: str = "final") -> str:
    return PACKS.get(pack, {}).get("style", {}).get(brief["style"], brief["style_text"])


def _counts(total: int, shares: dict, floor: int) -> dict:
    """Briefs per subject: its share of `total`, at least `floor`, summing to at least `total` (largest remainder first)."""
    raw = {k: shares[k] * total for k in shares}
    n = {k: max(floor, int(v)) for k, v in raw.items()}
    for k in sorted(shares, key=lambda k: (raw[k] - int(raw[k]), k), reverse=True):
        if sum(n.values()) >= total:
            break
        n[k] += 1
    return n


def _sequence(counts: dict) -> list[str]:
    """Subjects spread evenly over the list (the j-th of n sits at (j+.5)/n), so the briefs of one style, taken in runs, differ."""
    slots = [((j + 0.5) / n, i, k) for i, k in enumerate(SUBJECTS) for n in [counts[k]] for j in range(n)]
    return [k for _, _, k in sorted(slots)]


def cluster_briefs(part: str) -> list[dict]:
    """The named gap-cluster entries of a split: (cluster, style, subject, noun), styles cycling within a cluster."""
    out = []
    for name, c in CLUSTER_NOUNS.items():
        for i, item in enumerate(c[part]):
            subject, noun = item if isinstance(item, tuple) else (c["subject"], item)
            out.append({"cluster": name, "style": c["styles"][i % len(c["styles"])], "subject": subject, "noun": noun})
    return out


def _balance(need: dict, total: int, shares: dict, keep: dict) -> dict:
    """Trim or top up per-subject counts so they sum to `total`: trim the subject furthest above its floor first, top up by share."""
    order = sorted(SUBJECTS, key=lambda k: (shares[k], k))
    while sum(need.values()) > total:
        k = max((k for k in order if need[k] > 0), key=lambda k: (need[k] + keep[k], shares[k]))
        need[k] -= 1
    i = 0
    while sum(need.values()) < total:
        need[order[::-1][i % len(order)]] += 1
        i += 1
    return need


def _fill_counts(part: str, per_style: dict, fixed: list[dict]) -> dict:
    """Subjects of the ordinary (grid) briefs: the share-based counts, less what the cluster briefs already cover."""
    shares = {k: v["share"] for k, v in TAXONOMY["subjects"].items()}
    floor = TAXONOMY["briefs"]["subject_min"][part]
    want = _counts(sum(per_style.values()), shares, floor)
    have = {k: sum(1 for f in fixed if f["subject"] == k) for k in SUBJECTS}
    need = {k: max(0, want[k] - have[k]) for k in SUBJECTS}
    return _balance(need, sum(per_style.values()) - len(fixed), shares, {k: have[k] - floor for k in SUBJECTS})


def weight_layer(part: str, base: list[dict]) -> tuple[dict, list[str]]:
    """The weighting layer (round 2): extra briefs per style so each style's total follows its blended survey and corpus
    share (`taxonomy.json` `weighted_briefs`), and subjects follow their blended shares. The base layer keeps its briefs and ids, so
    renders made for it stay valid. Returns {style: extra count} and the subject sequence of the extra briefs."""
    extra = {s: max(0, TAXONOMY["styles"][s]["weighted_briefs"] - sum(1 for b in base if b["style"] == s)) for s in STYLES}
    total = sum(extra.values())
    if not total:
        return extra, []
    shares = {k: v["blend_share"] for k, v in TAXONOMY["subjects"].items()}
    have = {k: sum(1 for b in base if b["subject"] == k) for k in SUBJECTS}
    floor = TAXONOMY["briefs"]["subject_min"][part]
    want = _counts(len(base) + total, shares, floor)
    need = _balance({k: max(0, want[k] - have[k]) for k in SUBJECTS}, total, shares, {k: have[k] - floor for k in SUBJECTS})
    return extra, _sequence(need)


def _mk(part, style, subject, noun, colour, i, cluster=None, tag=None):
    pattern = is_pattern(subject, noun)
    isolated = subject in ISOLATED and not pattern
    b = {"id": f"{tag or part}_{style}_{subject}_{i}", "split": part, "style": style, "subject": subject,
         "noun": noun, "colour": colour, "prompt": prompt(subject, noun, colour, style == "dark_moody"),
         "style_text": STYLE_TEXT[style], "size": list(SIZES[subject]),
         "isolated": isolated, "single": isolated and subject not in MULTI, "dark": style == "dark_moody"}
    if subject == "text_graphic":
        b["text"] = noun
    if cluster:
        b["cluster"] = cluster
    return b


def r1_briefs() -> list[dict]:
    """Round 1's held briefs (126; the 20 first style groups), under their round-1 ids, as the `held1` split: the same-briefs
    comparison of the round-2 recipes with round 1. Read from the round-1 manifest kept beside the bench outputs."""
    from paths import runtime_home
    f = runtime_home / "output/blocks/generate/r1_manifest.json"
    if not f.is_file():
        return []
    out = []
    for c in json.loads(f.read_text())["cases"]:
        b = c["brief"]
        if b["split"] == "held":
            out.append({**b, "id": "held1" + b["id"][4:], "split": "held1"})
    return out


def briefs(split: str | None = None) -> list[dict]:
    """Every brief of a split (`tune`, `held`, `held1`, or the first two), in a fixed order. Colours cycle so each style sees all hues."""
    out = []
    for part in ("tune", "held") if split is None else (split,):
        if part == "held1":
            out += r1_briefs()
            continue
        per_style = TAXONOMY["briefs"]["style"][part]
        fixed = cluster_briefs(part)
        rest = {s: per_style[s] - sum(1 for f in fixed if f["style"] == s) for s in STYLES}
        assert min(rest.values()) >= 0, rest
        seq = _sequence(_fill_counts(part, per_style, fixed))
        used = {k: 0 for k in SUBJECTS}
        seen = {s: {} for s in STYLES}
        pos = 0

        def add(si, style, subject, noun, cluster=None):
            nonlocal pos
            pos += 1
            i = seen[style][subject] = seen[style].get(subject, -1) + 1
            colour = None if style in NO_COLOUR else COLOURS[(si * 5 + pos * 3 + (1 if part == "held" else 0)) % len(COLOURS)]
            b = _mk(part, style, subject, noun, colour, i, cluster)
            b["layer"] = "weight" if pos > base_n[0] else "base"
            out.append(b)

        def draw(subject):
            pool = NOUNS[subject][part]
            noun = pool[used[subject] % len(pool)]
            used[subject] += 1
            return noun

        base_n = [10 ** 9]
        start = len(out)
        for si, style in enumerate(STYLES):
            for f in (f for f in fixed if f["style"] == style):
                add(si, style, f["subject"], f["noun"], f["cluster"])
            for _ in range(rest[style]):
                subject = seq.pop(0)
                add(si, style, subject, draw(subject))
        extra, wseq = weight_layer(part, out[start:])
        base_n[0] = pos
        for si, style in enumerate(STYLES):
            for _ in range(extra[style]):
                subject = wseq.pop(0)
                add(si, style, subject, draw(subject))
    return out


REF_PER_STYLE = 2  # reference briefs per style: each draws again the subject of one tuning brief
REF_SUBJECTS = ("human", "humanoid", "animal", "creature", "prop", "vehicle")  # a subject with an identity to keep


def ref_briefs() -> list[dict]:
    """Reference-conditioned briefs: "draw the same subject as image 1 again". The reference is a passing render of a tuning
    brief (`ref_of`), chosen when the bench runs. Single isolated subjects only (identity-bearing ones first): a scene has no
    identity to keep."""
    out = []
    tune = briefs("tune")
    for style in STYLES:
        mine = [b for b in tune if b["style"] == style and b["single"]]
        mine.sort(key=lambda b: b["subject"] not in REF_SUBJECTS)
        for i, b in enumerate(mine[:REF_PER_STYLE]):
            bg = BACKDROP_DARK if b["dark"] else BACKDROP
            again = f"Use image 1 as the reference for the subject. Draw the same {b['noun']} again, seen from a slightly different angle, {bg}."
            out.append({**b, "id": f"ref_{style}_{b['subject']}_{i}", "split": "ref", "prompt": again, "ref_of": b["id"]})
    return out


def by_id() -> dict:
    return {b["id"]: b for b in briefs() + briefs("held1") + ref_briefs()}


def all_nouns(subject: str) -> list[str]:
    """Every noun of a subject group over both splits and the gap clusters: the candidates `prompt_match` ranks against."""
    out = list(NOUNS[subject]["tune"]) + list(NOUNS[subject]["held"])
    for c in CLUSTER_NOUNS.values():
        for part in ("tune", "held"):
            for item in c[part]:
                sub, noun = item if isinstance(item, tuple) else (c["subject"], item)
                if sub == subject and noun not in out:
                    out.append(noun)
    return out


def manifest(created_at: str = "") -> dict:
    """The case-set manifest the bench harness loads: one case per brief, no image (the image is rendered)."""
    cases = [{"id": b["id"], "style": b["style"], "subject": b["subject"], "split": b["split"], "brief": b,
              "tags": [b["split"]], "source": {"kind": "generated", "recipe": "gbriefs.briefs"}, "licence": "CC0-1.0"}
             for b in briefs() + briefs("held1") + ref_briefs()]
    return {"schema": "artpipe.block_cases/1", "set": "genbriefs", "created_at": created_at, "blocks": ["generate"],
            "builder": "eval/artpipe/blocks/generate/gbriefs.py", "cases": cases}
