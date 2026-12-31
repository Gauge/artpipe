"""Round 12: build the broad labelled set. Stage 1 makes 36 reference designs (9 subject groups x 4 styles), stage 2 makes 6 renders of each
conditioned on its reference (other view, pose, lighting, background or crop), the unaligned "generate" case. All trial art is clothed and non-explicit.
The groups follow what Civitai image tags and the generate block's pilot cover (characters, creatures, props, vehicles, buildings, interiors, scenery,
food, signs with text); the generate block's own taxonomy had not landed in its report when this was written.
Usage: python -I reviewer_set_r12.py jobs --out DIR [--stage refs|renders] [--refs-dir DIR]     writes DIR/refs_job.json or DIR/renders_job.json
"""
import argparse, json
from pathlib import Path

STYLES = {
    "cel_anime": "cel-shaded anime illustration, clean lineart, flat colours",
    "pixel_art": "16-bit pixel art, limited palette, crisp pixels",
    "flat_vector": "flat vector illustration, simple geometric shapes, solid colours, no outlines",
    "painterly": "painterly gouache illustration, visible brush strokes",
    "photoreal": "photorealistic photograph, natural light, sharp focus",
    "toon_3d": "stylised 3D render, soft toon shading, smooth materials",
    "ink_comic": "black ink comic drawing with halftone shading",
    "watercolour": "soft watercolour painting on paper, loose washes",
    "low_poly": "low-poly 3D render, faceted flat-shaded surfaces",
}
# (group, subject id, prompt subject, style key); 36 references
SUBJECTS = [
    ("character", "ranger_girl", "a young ranger with a green hooded cloak, a leather satchel and a silver brooch, full body, standing, plain grey background", "cel_anime"),
    ("character", "pixel_knight", "a knight in blue armour with a red plume and a round shield, full body, standing, plain background", "pixel_art"),
    ("character", "market_vendor", "a smiling market vendor in an orange apron with a striped scarf, full body, standing, plain background", "flat_vector"),
    ("character", "old_traveller", "an old traveller with a white beard, a brown coat and a walking stick, full body, plain background", "painterly"),
    ("creature", "fox_spirit", "a small fox spirit with two tails and a red ribbon around its neck, full body, plain background", "watercolour"),
    ("creature", "stone_golem", "a moss-covered stone golem with glowing blue eyes, full body, plain background", "toon_3d"),
    ("creature", "forest_dragon", "a forest dragon with green scales, amber horns and small wings, full body, plain background", "ink_comic"),
    ("creature", "robot_dog", "a friendly robot dog with a yellow body panel and an antenna on its back, full body, plain background", "low_poly"),
    ("prop", "crystal_staff", "a wooden magic staff topped with a purple crystal and a wrapped leather grip, plain background", "cel_anime"),
    ("prop", "potion_bottle", "a round glass potion bottle with a cork stopper, teal liquid and a paper label, plain background", "pixel_art"),
    ("prop", "iron_lantern", "an antique iron lantern with a glass panel and a chain handle, plain background", "photoreal"),
    ("prop", "armchair", "a mustard yellow armchair with wooden legs and a patterned cushion, plain background", "flat_vector"),
    ("vehicle", "rocket_ship", "a small retro rocket ship with red fins and round windows, plain background", "toon_3d"),
    ("vehicle", "delivery_van", "a vintage delivery van with a blue body and a cream roof, plain background", "painterly"),
    ("vehicle", "sail_boat", "a small wooden sailing boat with a white sail and a red flag, plain background", "watercolour"),
    ("vehicle", "hover_bike", "a futuristic hover bike with a glowing orange engine ring and a black seat, plain background", "ink_comic"),
    ("building", "stone_cottage", "a stone cottage with a thatched roof, a green door and a chimney with smoke", "painterly"),
    ("building", "pixel_castle", "a small castle with two towers, a drawbridge and blue banners", "pixel_art"),
    ("building", "lighthouse", "a striped red and white lighthouse on a rocky outcrop", "photoreal"),
    ("building", "market_stall", "a wooden market stall with a striped awning and crates of fruit", "low_poly"),
    ("interior", "reading_nook", "a cosy reading nook with an armchair, a floor lamp and a bookshelf", "cel_anime"),
    ("interior", "alchemy_lab", "an alchemy workshop with a wooden table, glass flasks and a hanging herb bundle", "toon_3d"),
    ("interior", "kitchen_scene", "a small sunny kitchen with a wooden table, a blue kettle and a window", "watercolour"),
    ("interior", "cabin_bedroom", "a log cabin bedroom with a quilt, a lantern and a round rug", "flat_vector"),
    ("scenery", "mountain_lake", "a mountain lake at dawn with pine trees and a small wooden jetty", "photoreal"),
    ("scenery", "desert_ruins", "ancient sandstone ruins in a desert with two palm trees", "ink_comic"),
    ("scenery", "pixel_forest", "a forest clearing with a campfire and a tent", "pixel_art"),
    ("scenery", "floating_islands", "three small floating islands with waterfalls and rope bridges", "cel_anime"),
    ("food", "layer_cake", "a three-layer strawberry cake with white frosting and fresh berries on a plate", "photoreal"),
    ("food", "ramen_bowl", "a bowl of ramen with an egg, green onions and a pair of chopsticks", "cel_anime"),
    ("food", "fruit_basket", "a wicker basket of apples, pears and grapes", "painterly"),
    ("food", "tea_set", "a ceramic teapot with two cups and a plate of biscuits", "flat_vector"),
    ("text", "cafe_sign", 'a hanging wooden cafe sign that reads "MOON CAFE" in white painted letters with a crescent moon', "painterly"),
    ("text", "shop_front", 'a bakery shop front with a sign that reads "FRESH BREAD" above the door', "toon_3d"),
    ("text", "poster", 'a travel poster with the title "VISIT THE COAST" in bold letters and a lighthouse illustration', "flat_vector"),
    ("text", "potion_label", 'a bottle with a paper label that reads "ELIXIR No. 7" in neat handwriting', "watercolour"),
]
VIEWS = {
    "character": ["the same character seen from the back, full body", "the same character walking to the left, side view, full body", "the same character sitting on a wooden stool, three-quarter view",
                  "the same character close-up portrait, head and shoulders", "the same character running, full body, in a forest", "the same character waving with one hand, full body"],
    "creature": ["the same creature seen from the side, full body", "the same creature seen from the back", "the same creature close-up of the head", "the same creature in a grassy meadow, three-quarter view",
                 "the same creature resting on the ground", "the same creature seen from above"],
    "prop": ["the same object seen from the side", "the same object seen from above", "the same object lying on a wooden table", "the same object close-up of its top half", "the same object on a stone floor, dim light",
             "the same object held in a hand against a plain background"],
    "vehicle": ["the same vehicle seen from the side", "the same vehicle seen from the front", "the same vehicle seen from the back, three-quarter view", "the same vehicle seen from above",
                "the same vehicle on a road or sea at sunset", "the same vehicle close-up of its front half"],
    "building": ["the same building seen from the side", "the same building seen from the back", "the same building at night with lit windows", "the same building in winter with snow",
                 "the same building seen from far away in a landscape", "the same building close-up of its entrance"],
    "interior": ["the same room seen from the opposite corner", "the same room at night with lamps on", "the same room with the main object close-up", "the same room seen from a low angle",
                 "the same room seen from above", "the same room in the morning light"],
    "scenery": ["the same place at sunset", "the same place seen from a higher viewpoint", "the same place in fog", "the same place close-up of the main feature", "the same place at night under stars",
                "the same place in autumn colours"],
    "food": ["the same dish seen from above", "the same dish seen from the side", "the same dish close-up", "the same dish on a rustic table with a napkin", "the same dish half eaten", "the same dish in dim candle light"],
    "text": ["the same item seen from the left at an angle", "the same item seen from the right at an angle", "the same item close-up of the lettering", "the same item at night under a street lamp",
             "the same item in rain", "the same item seen straight on, lower half cropped"],
}
SEED = 12100
# Stage 3 (no-reference bench): first-generation prompts, no reference, chosen to provoke the usual flaws (hands holding things, lettering, many small parts, crowds,
# repeating textures). 40 prompts x 4 styles taken in rotation from STYLES = 160 renders. Clothed and non-explicit.
T2I = [
    ("character", "barista", "a barista holding a coffee cup in both hands and smiling"),
    ("character", "guitarist", "a street musician playing an acoustic guitar, both hands on the instrument"),
    ("character", "handshake", "two people shaking hands in an office, both fully visible"),
    ("character", "chef", "a chef holding a knife in one hand and a tomato in the other"),
    ("character", "reader", "a person reading a book with one hand resting on their chin"),
    ("character", "dancer", "a dancer in mid-leap with arms stretched out"),
    ("character", "typist", "a person typing on a laptop, both hands visible on the keys"),
    ("character", "family", "a family of four walking together holding hands"),
    ("character", "archer", "an archer drawing a bow, full body"),
    ("character", "gardener", "a gardener holding a watering can and a bunch of flowers"),
    ("animal", "horse", "a horse standing in a field, full body"),
    ("animal", "cat_window", "a cat sitting on a windowsill looking outside"),
    ("animal", "bird_branch", "a small bird perched on a branch with its wings half open"),
    ("animal", "dog_ball", "a dog catching a ball in mid-air"),
    ("object", "bicycle", "a city bicycle leaning against a wall"),
    ("object", "wristwatch", "a wristwatch with visible numerals on its dial"),
    ("object", "keys", "a ring of five keys on a wooden table"),
    ("object", "glasses", "a pair of round glasses resting on an open book"),
    ("object", "piano", "an upright piano with its keyboard visible"),
    ("object", "umbrella", "a person's hand holding a red umbrella in the rain"),
    ("scene", "market", "a busy open-air market street with many people and stalls"),
    ("scene", "library", "the inside of a large library with tall shelves and reading tables"),
    ("scene", "kitchen", "a kitchen counter with utensils, bowls and fruit"),
    ("scene", "harbour", "a harbour with several small boats and a row of houses"),
    ("scene", "train_station", "a train station platform with a train and waiting passengers"),
    ("scene", "classroom", "a classroom with a teacher at a board and five students at desks"),
    ("scene", "festival", "a night festival with paper lanterns hanging across a street"),
    ("scene", "chessboard", "a chess game in progress on a board with all pieces visible"),
    ("texture", "brick", "a seamless brick wall texture"),
    ("texture", "fabric", "a woven fabric texture with a repeating pattern"),
    ("texture", "cobble", "cobblestone ground texture"),
    ("texture", "tiles", "a wall of patterned ceramic tiles"),
    ("text", "open_sign", 'a shop window with a neon sign that reads "OPEN LATE"'),
    ("text", "festival_poster", 'a poster with the title "HARBOR FESTIVAL" and the date "JUNE 14" in large letters'),
    ("text", "book_cover", 'a book cover with the title "THE LAST LIGHT" and an author name below it'),
    ("text", "street_sign", 'a street sign that reads "MAPLE STREET" on a lamp post'),
    ("text", "menu_board", 'a chalkboard menu listing "SOUP", "SALAD" and "TEA" with prices'),
    ("text", "t_shirt", 'a person wearing a t-shirt printed with the word "WAVES"'),
    ("text", "bus_stop", 'a bus stop with a timetable and the route number "42"'),
    ("text", "label_jar", 'three jars on a shelf with labels reading "HONEY", "JAM" and "TEA"'),
]


def refs_job(out):
    steps = []
    for n, (g, sid, subj, st) in enumerate(SUBJECTS):
        steps.append({"id": f"{st}_{sid}", "kind": "image", "model": "klein", "engine": "klein", "prompt": f"{subj}. {STYLES[st]}.", "width": 1024 if g in ("building", "interior", "scenery", "text", "vehicle") else 832,
                      "height": 768 if g in ("building", "interior", "scenery", "text", "vehicle") else 1216, "seed": SEED + n, "use_tuned_profile": False})
    return {"steps": steps}


def renders_job(out, refs_dir):
    steps = []
    for n, (g, sid, subj, st) in enumerate(SUBJECTS):
        ref = Path(refs_dir) / f"{st}_{sid}.png"
        if not ref.is_file():
            continue
        w, h = (1024, 768) if g in ("building", "interior", "scenery", "text", "vehicle") else (832, 1216)
        for k, v in enumerate(VIEWS[g]):
            steps.append({"id": f"{st}_{sid}__v{k}", "kind": "image", "model": "klein", "engine": "klein", "prompt": f"{v}. {STYLES[st]}.", "references": [str(ref)], "width": w, "height": h,
                          "seed": SEED + 100 + n * 10 + k, "use_tuned_profile": False})
    return {"steps": steps}


def t2i_job():
    keys = list(STYLES); steps = []
    for n, (g, sid, subj) in enumerate(T2I):
        for k in range(4):
            st = keys[(n * 4 + k * 2 + n // 9) % len(keys)]
            w, h = (1024, 768) if g in ("scene", "texture", "text") else (832, 1216) if g in ("character", "animal") else (1024, 1024)
            steps.append({"id": f"nr_{st}_{sid}", "kind": "image", "model": "klein", "engine": "klein", "prompt": f"{subj}. {STYLES[st]}.", "width": w, "height": h,
                          "seed": SEED + 1000 + n * 4 + k, "use_tuned_profile": False})
    return {"steps": steps}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["jobs"]); ap.add_argument("--out", required=True); ap.add_argument("--stage", choices=["refs", "renders", "t2i"], required=True); ap.add_argument("--refs-dir")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    j = refs_job(out) if a.stage == "refs" else t2i_job() if a.stage == "t2i" else renders_job(out, a.refs_dir)
    (out / f"{a.stage}_job.json").write_text(json.dumps(j, indent=1)); print(len(j["steps"]), "steps ->", out / f"{a.stage}_job.json")
