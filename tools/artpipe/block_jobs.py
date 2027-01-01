"""What each kind is for: the main block of a job, a helper behind one, or a delivery or check tool.

A main block gives a result that a caller can want by itself and that no other main block gives.
Plugins say it in the manifest field "job"; built-in kinds have no manifest, so theirs is here.

    {"AREA": {"NAME": "what you get"}}   main block; NAME is the goal or kind to route with
    {"helps": "KIND"}                    helper behind that main block
    {"tool": "delivery"} or {"tool": "check"}

This is information for the caller. Every kind can still be routed, described and used by its own name.
"""
import held
import model_profiles as profiles
import registry

# Headings of the list. None may be the name of a kind or goal, or a reader routes to the heading.
AREAS = ("2d pictures", "split layers", "2d figures", "game sprites", "surface textures", "video clips",
         "3d models", "3d motion", "3d scenes", "sound effects", "spoken voice", "music pieces")
TOOLS = ("delivery", "check")

# Front-door entries are jobs a caller can start without an Artpipe checkpoint.
# Specialist jobs and subsequent stages remain in the full catalogue.
STARTS = {
    "2D": {
        "image": ("words", "picture", "style ref"),
        "style_image": ("words+ref", "styled picture", "no ref"),
        "photo_drawing": ("photo+words", "2D drawing", "no photo"),
        "edit": ("image+words", "changed image", "crop"),
        "hand_repair": ("image+mask", "fixed hand", "no mask"),
        "cutout": ("image", "transparent PNG", "mask only"),
        "segment": ("image+names", "masks", "PNG cutout"),
        "layerfind": ("image+names", "layer plan", "layers exist"),
        "layerise": ("image+plan", "layers", "need plan"),
        "compose": ("images", "composite", "one image"),
        "refset": ("front", "character views", "no front"),
        "sprite": ("words", "still sprite", "motion"),
        "videosprite": ("still", "moving sprite", "no still"),
        "spritesheet": ("clip", "frames", "no clip"),
        "atlaspack": ("frames", "atlas", "no frames"),
        "material": ("words", "texture", "have photo"),
        "tile": ("image", "repeat", "no image"),
        "transform": ("image+size", "resized image", "redraw"),
        "crop": ("image+box", "crop", "resize"),
        "upscale": ("image", "enlargement", "crop"),
        "textblock": ("image", "letter masks", "objects"),
    },
    "Sound": {
        "sfx": ("words", "effect", "music"),
        "airnoise": ("room/wind", "loop", "specific event"),
        "music": ("words", "original music", "speech"),
        "voice": ("text", "speech", "singing"),
        "audiorepair": ("WAV", "clean audio", "new take"),
        "audioloop": ("WAV", "loop", "no recording"),
        "isolate": ("mixed WAV", "stems", "new sound"),
    },
    "Video": {
        "video": ("words", "clip", "have still"),
        "still_video": ("still+words", "clip", "no still"),
        "guidedvideo": ("stills", "bridge/loop", "no still"),
        "videocut": ("clips", "trim/join", "new motion"),
        "videoexport": ("clip+WAV", "film with sound", "no clip"),
        "videofill": ("fixed clip+mask", "object removed", "moving camera"),
    },
    "3D": {
        "mesh": ("one image", "GLB", "no image"),
        "finish3d": ("GLB", "finished GLB", "no mesh"),
        "photoscan": ("overlap photos", "mesh", "one view"),
        "lathe": ("profile", "turned mesh", "freeform"),
        "meshsplit": ("GLB", "disconnected parts", "touching parts"),
        "meshprep": ("GLB", "clean mesh", "no mesh"),
        "rig": ("GLB", "bones", "motion transfer"),
        "retarget": ("rig+motion", "animation", "no rig"),
        "scene3d": ("GLBs", "scene", "one object"),
        "glbcheck": ("GLB", "checks", "repair"),
    },
}


def starts(routes, aliases, hidden):
    """Build the menu from registered entry points, including new plugins."""
    groups = {group: dict(rows) for group, rows in STARTS.items()}
    for name, spec in registry.PLUGINS.items():
        if entry := spec.get("start"):
            groups[entry["group"]][name] = (entry["input"], entry["output"], entry["avoid"])
    for group, rows in groups.items():
        available = {name: entry for name, entry in rows.items()
                     if name not in hidden and (kind := aliases.get(name, name)) in routes and kind not in hidden}
        if available:
            yield group, available


BUILTIN = {
    "image": {"2d pictures": {
        "image": "generate from words (scene, figure, icon, prop)",
        "second_pass": "a finer version of the draft",
        "detail": "one face, hand or sign again",
        "enlarge": "larger, new texture",
        "sprite": "still sprite image"}},
    "edit": {"2d pictures": {"edit": "edit existing picture from text"}},
    "upscale": {"2d pictures": {"upscale": "sharpen or enlarge a picture"}},
    "depth": {"2d pictures": {"depth": "picture depth map"}},
    "pose": {"2d figures": {"pose": "figure in a named pose"}},
    "pixelize": {"game sprites": {"pixel": "pixel art"}},
    "dirsprite": {"game sprites": {"dirsprite": "sprites from 3D model facings"}},
    "vid2sheet": {"game sprites": {"spritesheet": "extract a sprite sheet from video",
                                   "videosprite": "sprite animation clip"}},
    "particles": {"game sprites": {"fx": "effects: sparks, fire, smoke, bursts"}},
    "autotile": {"game sprites": {"autotile": "tiles that join on a map"}},
    "tile": {"surface textures": {"material": "seamless surface with relief map"}},
    "video": {"video clips": {"video": "video from words or a still"}},
    "interpolate": {"video clips": {"interpolate": "smoother, slower or higher FPS"}},
    "mesh": {"3d models": {"model": "3D from words; glbpack exports to GLB", "reconstruct": "3D from one picture"}},
    "rig": {"3d motion": {"rig": "add bones to a 3D model"}},
    "retarget": {"3d motion": {"retarget": "transfer motion between skeletons"}},
    "parallax": {"3d scenes": {"parallax": "flat layers with parallax depth"}},
    "audio": {"sound effects": {"foley": "single sound effect", "ambienceloop": "generate ambience loops"},
              "music pieces": {"music": "one-shot songs with lyrics or instrumentals",
                               "score": "music loops on the beat"}},
    "uisound": {"sound effects": {"uisound": "interface clicks and chimes"}},
    **{kind: {"helps": main} for main, kinds in {
        "repaint": "repair", "layerise": "layers", "image": "looklock multiview litsprite", "cutoutrig": "animate",
        "particles": "vfx3d", "dirsprite": "voxstack", "relight": "normalmap", "mesh": "meshprep", "modular": "tile3d",
        "parallax": "diorama", "audio": "sfxvar audioloop"}.items() for kind in kinds.split()},
    **dict.fromkeys("atlas atlaspack flipbook animexport impostor shadowproxy subtitles audiopack".split(), {"tool": "delivery"}),
    **dict.fromkeys("qacheck dircheck animqa glbcheck wavcheck audioqa".split(), {"tool": "check"}),
}
# Goals the list leaves out, and the block that gives their result.
GOALS = {"identity": "edit", "backdrop": "image", "gameprop": "mesh", "turntable": "lathe", "motion": "dirsprite"}


# Helpers with a useful standalone result also get a line in the catalogue.
ENTRY_POINTS = {
    "2d pictures": {"portrait": "one face", "repair": "repair a scratch or stain", "inpaint": "replace or erase content in a marked area",
                    "outpaint": "extend the edges of a still picture"},
    "split layers": {
        "layerfind": "find the things and their order",
        "layeredge": "clean the edges of rough masks",
        "layerorder": "order overlapping parts",
        "layershadow": "lift cast shadows",
        "layerwork": "work on one layer, such as its gaps",
        "layerfill": "fill what other layers hide",
        "layerclean": "clean edges and specks",
        "layerexport": "PSD, ORA, PNG, Spine or DragonBones",
    },
    "game sprites": {"litsprite": "sprite lighting maps with previews",
                     "pixelicon": "tiny pixel icon from a picture",
                     "atlaspack": "pack sprite frames into a sheet",
                     "shadowproxy": "flat shadow under a cut-out"},
    "video clips": {"guidedvideo": "video between stills or looping",
                    "videoexport": "add audio or captions to a clip"},
    "3d scenes": {"diorama": "3D diorama from layers"},
    "sound effects": {"airnoise": "loop wind or room tone on CPU", "audioloop": "loop existing audio; wavcheck checks joins"},
    "spoken voice": {"voice": "read text aloud; CPU Kokoro", "dialoguebank": "spoken lines, one voice per speaker",
                     "transcriptalign": "time captions to speech"},
}

# Keep these beside the public block names. A hint describes the example,
# not every input format or alternative accepted by the block.
INPUT_HINTS = {
    "edit": "Use a picture of someone wearing a jacket for $source.",
    "upscale": "Use the original picture for $source.",
    "depth": "Use a picture with foreground and background for $source.",
    "cutout": "Use a picture of one subject for $image.",
    "livesplash": "Use layerset.json for $layerset and match the motion keys to its layer names.",
    "recolour": "Use the picture to recolour for $image.",
    "relight": "Use a picture to light for $picture.",
    "repaint": "Use a table photo for $source and a matching $mask with white where the cup goes.",
    "textblock": "Use a picture containing text for $picture.",
    "vectorise": "Use a simple icon image for $icon.",
    "compose": "Use a background picture for $background and a transparent PNG for $foreground.",
    "layerise": "Use a scene with distinct subjects for $picture.",
    "layerfind": "Use the picture to take apart for $picture.",
    "layeredge": "Use the picture for $picture and a rough mask of one thing in it, in white, for $mask.",
    "layerorder": "Use the picture for $picture and its elements.json from layerfind, or parts.json from segment, for $elements.",
    "layershadow": "Use a picture with cast shadows for $picture.",
    "layerwork": "Use layerset.json for $layerset and the picture it was made from for $picture. Set layer to one of its names.",
    "layerfill": "Use layerset.json for $layerset and the picture it was made from for $picture.",
    "layerclean": "Use layerset.json for $layerset and the picture it was made from for $picture.",
    "layerexport": "Use layerset.json for $layerset.",
    "partsplit": "Supply $picture and a matching $figure_mask with the figure in white.",
    "segment": "Use a picture of a lamp for $image.",
    "loratrain": "Use dataset.json from loraprep for $dataset.",
    "portraitset": "Supply $portrait and matching masks for $face and $eyes.",
    "refset": "Use an approved character picture for $character.",
    "spritesheet": "Use a clip or a folder of numbered PNG frames for $source.",
    "videosprite": "Use a still picture of the character for $source.",
    "dirsprite": "Use a GLB model for $source.",
    "shadowproxy": "Use a transparent PNG for $source. The flat shadow is @asset/contact_shadow.png; a shadow GLB comes with it.",
    "autotile": "Use matching tile images for $source and $transition.",
    "atlaspack": "Use a folder of existing sprite frames for $frames.",
    "cutoutrig": "Supply a figure $flat, a transparent $glove and matching $body_mask and $arm_mask images.",
    "fontatlas": "Use a font file such as a TTF for $font.",
    "turn3d": "Use flatlit.json for $bundle and matching elements.json with tree.json beside it for $parts.",
    "uikit": "Use a panel picture with a stretchable centre for $panel.",
    "phototile": "Use a front-on photo of a surface for $photo.",
    "interpolate": "Use a folder of numbered PNG frames or frames.json for $source.",
    "videocut": "Supply two video files for $clip_a and $clip_b.",
    "videofill": "Supply a fixed-camera $clip and a matching $mask showing the object and shadow in white.",
    "videoupscale": "Use a video file or frames.json for $clip.",
    "videoexport": "Use $frames for the clip or sequence and $mix for the audio.",
    "reconstruct": "Use a clear picture of a single object for $source.",
    "basemesh": "Supply the bald, plain figure as $front, $left, $back and $right and the sheet's camera.json for $camera.",
    "refsheet": "Supply character.json with words, style, age, height and seed for $character.",
    "dresslook": "Supply character.json of a finished character folder for $character and its folder 6-objects for $objects.",
    "refsheet": "Supply character.json with words, style, age, height and seed for $character.",
    "greybody": "Supply character.json for $character and the folder with the four dressed views and camera.json for $sheet.",
    "wardrobe": "Supply character.json for $character and the folder with the four dressed views for $sheet.",
    "undress": "Supply character.json for $character, the sheet folder for $sheet and the folder with the grey body for $body.",
    "charfit": "Supply a rigged GLB for $rig and an aligned garment GLB for $clothes.",
    "meshdetail": "Supply a static GLB for $mesh and an aligned front view for $picture.",
    "meshsplit": "Use the GLB model to split for $glb.",
    "photoscan": "Supply overlapping photos for $left, $center and $right and a separate view for $check.",
    "retexture": "Use a textured GLB of a radio for $model.",
    "splatgen": "Use a picture showing one whole object for $picture.",
    "rig": "Use an unrigged GLB for $source. For a jointed prop supply template and rigid_parts.",
    "retarget": "Use a rigged humanoid GLB for $source.",
    "faceanim": "Supply a GLB with facial shapes for $face, speech WAV for $audio and matching mouth JSON for $cues.",
    "fracture": "Use a closed solid GLB mesh for $glb.",
    "mocap": "Supply a full-body clip for $video and a rigged humanoid GLB for $rig.",
    "parallax": "Use a background image for $far and a transparent foreground PNG for $near.",
    "scene3d": "Supply two GLB models for $first and $second.",
    "audiorepair": "Use a WAV recording for $take.",
    "isolate": "Use a mixed WAV recording for $audio.",
    "mixpreview": "Use separate WAV tracks for $dialogue, $effects and $music.",
    "videofoley": "Supply a clip for $video and a short WAV effect for $tap.",
    "lipsync": "Use a spoken WAV recording for $audio.",
    "voicefill": "Use a WAV of someone saying ‘channel three’ for $recording.",
    "voicefx": "Use a spoken WAV recording for $take.",
    "audio2midi": "Use an isolated instrument WAV for $stem.",
    "repair": "Supply a photo for $source and a matching $mask with white over the damage.",
    "inpaint": "Supply a picture for $source and a matching $mask with white where the lantern goes.",
    "outpaint": "Use the picture to extend for $source.",
    "litsprite": "Use a transparent PNG sprite for $source.",
    "guidedvideo": "Use a still picture of a pennant for $image.",
    "diorama": "Use a scene picture with foreground and background for $source.",
    "audioloop": "Use a WAV recording of a steady sound for $source.",
    "transcriptalign": "Use a WAV of someone saying ‘the recording is ready’ for $audio.",
}


def job(kind):
    kind = profiles.ALIAS_OF.get(kind, kind)
    return registry.PLUGINS[kind].get("job") if kind in registry.PLUGINS else BUILTIN.get(kind)


def main_block(name):
    """The main block for a kind or goal: itself, or the one it helps. None for a delivery or check tool."""
    for kind in (*BUILTIN, *registry.PLUGINS):
        if any(name in names for area, names in (job(kind) or {}).items() if area in AREAS):
            return kind
    name = GOALS.get(name, name)
    found = job(name) or {}
    if "helps" in found:
        return found["helps"]
    return None if "tool" in found or not found else profiles.ALIAS_OF.get(name, name)


def helpers(kind, *, hidden=None):
    hidden = held.names() if hidden is None else hidden
    return [k for k in (*BUILTIN, *registry.PLUGINS) if k not in hidden and (job(k) or {}).get("helps") == kind]


def place(name, *, hidden=None):
    """Fields that route adds for one goal or kind."""
    hidden = held.names() if hidden is None else hidden
    block = main_block(name)
    if block is None or block in hidden:
        tool = (job(name) or {}).get("tool")
        return {"tool": tool} if tool else {}
    behind = [] if "helps" in (job(name) or {}) else helpers(block, hidden=hidden)
    info = {"main_block": block, **({"helpers": behind} if behind else {})}
    if block in ("lathe", "mesh", "rig"):
        info["moving_parts"] = (
            "For a prop with moving parts build each piece as a separate named mesh. "
            "A picture-to-mesh run makes one skin. For turned shapes use lathe parts with at and axis. "
            "Then give rig a joint template and rigid_parts mapping each mesh name to one bone. "
            "See ./art describe lathe rig"
        )
    return info


SPLIT_LAYERS_ORDER = (
    "layerfind", "partsplit", "segment", "layeredge", "layerorder", "layershadow",
    "layerwork", "layerfill", "layerclean", "layerexport", "layerise", "compose",
)


def listing(kinds):
    """Main blocks by area in plain words, then the tools by name. A tool with a line of its own is not named again."""
    hidden = held.names()
    kinds = [kind for kind in kinds if kind not in hidden]
    lines = {name for entries in ENTRY_POINTS.values() for name in entries}
    blocks = {area: {} for area in AREAS}
    tools = {tool: [] for tool in TOOLS}
    for kind in kinds:
        if kind in profiles.ALIAS_OF:
            continue
        for key, value in (job(kind) or {}).items():
            if key in blocks:
                blocks[key].update(value)
            elif key == "tool" and kind not in lines:
                tools[value].append(kind)
    for area, entries in ENTRY_POINTS.items():
        blocks[area].update({name: words for name, words in entries.items() if name in kinds})
    if "split layers" in blocks:
        split = blocks["split layers"]
        blocks["split layers"] = {
            **{name: split[name] for name in SPLIT_LAYERS_ORDER if name in split},
            **{name: words for name, words in split.items() if name not in SPLIT_LAYERS_ORDER},
        }
    if hidden:      # what is flat among the scenes stands with the pictures, and no heading speaks of 3D
        for area in [area for area in AREAS if area.startswith("3d ")]:
            blocks["2d pictures"].update({name: words for name, words in blocks.pop(area).items() if name not in hidden})
    return blocks, {tool: " ".join(names) for tool, names in tools.items()}


def problems(kinds, goals):
    """What ./art check reports: every kind has one valid job and every name can be routed."""
    found, names = {}, {}
    for area in AREAS:
        if area in kinds or area in goals:
            found[f"job area {area}"] = "is also a name to route to; rename the heading"
    for kind in kinds:
        spec = job(kind)
        if not isinstance(spec, dict) or not spec:
            found[f"job of {kind}"] = "missing: say what the kind is for, see tools/artpipe/block_jobs.py"
        elif set(spec) == {"helps"}:
            target = job(spec["helps"]) if spec["helps"] in kinds else None
            if not target or set(target) - set(AREAS):
                found[f"job of {kind}"] = f"helps {spec['helps']}, which is not a main block"
        elif set(spec) == {"tool"}:
            if spec["tool"] not in TOOLS:
                found[f"job of {kind}"] = f"tool must be one of {', '.join(TOOLS)}"
        elif set(spec) - set(AREAS):
            found[f"job of {kind}"] = f"unknown area; use {', '.join(AREAS)}, helps or tool"
        elif kind not in profiles.ALIAS_OF:
            for area, rows in spec.items():
                for name, words in rows.items():
                    if name not in kinds and name not in goals:
                        found[f"job of {kind}"] = f"{name} is neither a goal nor a kind"
                    elif name in names:
                        found[f"job of {kind}"] = f"{name} is already the job of {names[name]}"
                    elif not isinstance(words, str) or not words.strip() or len(words.split()) > 16:
                        found[f"job of {kind}"] = f"{name} needs up to 16 plain words"
                    names[name] = kind
    for goal in goals:
        if goal not in names and goal not in GOALS:
            found[f"job of goal {goal}"] = "missing from the list and from block_jobs.GOALS"
    return found
