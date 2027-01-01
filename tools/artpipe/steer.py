"""Compile short asset briefs to ordinary Artpipe jobs. No model or server access."""

from copy import deepcopy
from difflib import SequenceMatcher
from pathlib import Path
import json
import math
import re
import shlex

import acestep
import artifacts
import block_jobs
import chain_recipes
import choice
import contract
import depth_map
import drawing_defaults
import finishing
import flow
import held
import litsprite
import model_profiles as profiles
import rigging
import registry
import repair_families
import shapes
from runs import bundle_files
import paths
import placement
import multiview
import multi_route
import vid2sheet
import wavcheck
import interpolate
import video
import sprites
import vfx3d


# A brief names a goal, with ordinary fields for its first step. Following
# steps get their own settings under their kind name. Indexes point backwards.
# (primary kind, fixed first-step fields, [(kind, source index, sidecar)])
FLOWS = {
    "sprite": ("prop", {}, []),
    "pixel": ("prop", {}, []),
    "identity": ("edit", {}, []),
    # Stages of a picture, on any earlier one. flow.chain writes their steps.
    "second_pass": ("img2img", {}, []),
    "detail": ("repaint", {"method": "paint"}, []),
    "enlarge": ("img2img", {}, []),
    "backdrop": ("background", {}, [("depth", 0, "")]),
    "material": ("texture", {}, []),
    "model": ("prop", {"cutout": True}, [("mesh", 0, ""), ("glbcheck", 1, "")]),
    "gameprop": ("prop", {"cutout": True}, [("mesh", 0, ""), ("meshprep", 1, ""), ("glbcheck", 2, "")]),
    "reconstruct": ("mesh", {}, [("glbcheck", 0, "")]),
    "turntable": ("lathe", {}, [("glbcheck", 0, ""), ("dirsprite", 0, ""), ("flipbook", 2, "/atlas.json")]),
    "motion": ("dirsprite", {"directions": 1, "require_animation": True}, [("flipbook", 0, "/atlas.json")]),
    "fx": ("particles", {}, [("flipbook", 0, "/atlas.json")]),
    "spritesheet": ("vid2sheet", {}, []),
    "videosprite": ("video", {}, []),
    "dialogue": ("voice", {}, [("subtitles", 0, "/cues.json")]),
    "score": ("music", {"loop":True}, [("wavcheck", 0, "")]),
    "foley": ("sfx", {}, [("wavcheck", 0, "")]),
    "ambienceloop": ("sfx", {}, [("audioloop", 0, ""), ("wavcheck", 1, "")]),
}
PIXEL_NOTE = ("A picture of {}in pixel style, not on a real pixel grid. For one, cut it out and take it through pixelize, "
              "with `size` in cells: ./art route pixelize.")
# Sensible follow-up steps for goals that stop after the requested step so the caller can inspect first.
NEXT_STEPS = {
    "sprite": [
        {"goal": "cutout", "route": "./art route cutout",
         "brief": {"goal": "cutout", "input": "@RUN:asset", "engine": "?"}},
        {"goal": "edit", "route": "./art route edit",
         "brief": {"goal": "edit", "input": "@RUN:asset", "prompt": "?"}},
    ],
    "pixel": [
        {"goal": "cutout", "route": "./art route cutout",
         "brief": {"goal": "cutout", "input": "@RUN:asset", "engine": "?"}},
        {"goal": "pixelize", "route": "./art route pixelize",
         "brief": {"goal": "pixelize", "input": "@RUN:asset", "size": "?", "palette": "?", "colors": "?", "outline": "?"}},
    ],
    "material": [
        {"goal": "tile", "route": "./art route tile",
         "brief": {"goal": "tile", "input": "@RUN:asset", "redraw": "?"}},
        {"goal": "normalmap", "route": "./art route normalmap",
         "brief": {"goal": "normalmap", "input": "@RUN:asset", "strength": "?"}},
    ],
    "videosprite": [
        {"goal": "vid2sheet", "route": "./art route vid2sheet",
         "brief": {"goal": "vid2sheet", "input": "@RUN:asset/frames", "alpha": "?", "anchor": "?", "fps": "?"}},
        {"goal": "animqa", "route": "./art route animqa",
         "brief": {"goal": "animqa", "input": "@RUN:asset/frames.json"}},
        {"goal": "atlas", "route": "./art route atlas",
         "brief": {"goal": "atlas", "input": "@RUN:asset/frames.json", "pivot": "?"}},
        {"goal": "flipbook", "route": "./art route flipbook",
         "brief": {"goal": "flipbook", "input": "@RUN:asset/atlas.json", "origin": "?"}},
    ],
    "spritesheet": [
        {"goal": "animqa", "route": "./art route animqa",
         "brief": {"goal": "animqa", "input": "@RUN:asset/frames.json"}},
        {"goal": "atlas", "route": "./art route atlas",
         "brief": {"goal": "atlas", "input": "@RUN:asset/frames.json", "pivot": "?"}},
        {"goal": "atlaspack", "route": "./art route atlaspack",
         "brief": {"goal": "atlaspack", "input": "@RUN:asset/frames.json", "trim": "?", "max_size": "?"}},
        {"goal": "flipbook", "route": "./art route flipbook",
         "brief": {"goal": "flipbook", "input": "@RUN:asset/atlas.json", "origin": "?"}},
    ],
}
_REMOVED_NESTED = {
    "sprite": ("cutout", "cutout_engine", "clean_haze"),
    "pixel": ("cutout", "cutout_engine", "pixelize"),
    "material": ("tile", "normalmap"),
    "videosprite": ("vid2sheet", "atlas", "atlaspack", "flipbook"),
    "spritesheet": ("atlas", "atlaspack", "flipbook"),
}
EXAMPLES = {
    "sprite": {"prompt": "An orange ceramic mug"},
    "pixel": {"prompt": "A small brass lantern"},
    "identity": {"input": "$source", "engine": "klein", "steps": 4, "sampler": "euler", "scheduler": "simple", "prompt": "Slight smile. Preserve identity, framing and wardrobe."},
    "second_pass": {"input": "$source", "prompt": "A ceramic cup", "engine": "sdxl", "steps": 28, "cfg": 6, "sampler": "dpmpp_2m", "scheduler": "karras", "scale": 1.5, "denoise": 0.45},
    "detail": {"input": "$source", "prompt": "A ceramic cup", "engine": "sdxl", "steps": 28, "cfg": 6, "sampler": "dpmpp_2m", "scheduler": "karras", "part": "cup", "denoise": 0.4},
    "enlarge": {"input": "$source", "prompt": "A ceramic cup", "engine": "sdxl", "steps": 28, "cfg": 6, "sampler": "dpmpp_2m", "scheduler": "karras", "scale": 2, "denoise": 0.2},
    "backdrop": {"prompt": "Twilight in a hilltop observatory"},
    "material": {"prompt": "Weathered stone floor, seen straight from above, flat surface filling the frame, even light"},
    "model": {"prompt": "An ergonomic desk chair"},
    "gameprop": {"prompt": "A clay jug", "meshprep": {"height": 0.3, "max_triangles": 2000}},
    "reconstruct": {"input": "$source"},
    "turntable": {"profile": [[0, 0.16], [0.35, 0.31], [0.7, 0.1], [0.9, 0.11], [1, 0.09]], "dirsprite": {"directions": 8}},
    "motion": {"input": "$source", "frames": 12},
    "fx": {"effect": "embers", "palette": ["#da2844", "#ff790e", "#ffe589"]},
    "spritesheet": {"input": "$source", "alpha": "luma", "fps": 12},
    "videosprite": {"input": "$source", "prompt": "The character waves. Fixed camera."},
    "video": {"prompt": "A small red boat crosses a calm bay from left to right. Steady camera."},
    "dialogue": {"text": "The recording is ready."},
    "score": {"prompt":"Instrumental electric piano", "bars":4, "bpm":80},
    "foley": {"prompt":"One dry bootstep on stone", "seconds":2},
    "ambienceloop": {"prompt":"Continuous gentle wind in grass", "seconds":8},
}
AUDIO_GOALS = ("score", "foley", "dialogue", "ambienceloop", "audioloop")
SCORE_TEMPO_SUFFIX = ". Steady {bpm} BPM, {meter} beats per bar, seamless {bars}-bar loop."
# One page per built-in kind: docs/artpipe/kinds/KIND.md. Kinds without a page of their own read these.
GUIDES = {"image": "kinds/image", "inpaint": "kinds/repair", "outpaint": "kinds/repair",
          "img2img": "kinds/repair", "music": "kinds/music", "sfx": "kinds/audio",
          **dict.fromkeys(profiles.ALIASES["image"], "kinds/image")}
GOAL_GUIDES = {
    "second_pass": "docs/artpipe/workflows/how-a-picture-is-made.md#later-stages-and-delivery",
    "enlarge": "docs/artpipe/workflows/how-a-picture-is-made.md#later-stages-and-delivery",
    "portrait": "docs/artpipe/workflows/images.md#pick-the-goal",
    "material": "docs/artpipe/kinds/tile.md",
    "score": "docs/artpipe/workflows/audio.md",
}
# A film from words takes its look from a picture generated first: a wrong picture shows after seconds, a wrong film after a minute.
START = {"picture": "default: generates a picture, then films it. The picture is an output of its own. Its model, settings and other fields go in picture",
         "words": "films straight from the words. Choose it when the movement matters more than the look"}
LONGER_FILM = (
    "For a 10 s film at natural speed, generate two 121-frame clips at 24 fps, start the second from "
    "@shot1/frames/0120.png, join ['@shot1/frames.json', '@shot2/frames.json'] with videocut (end=5 per clip, "
    "240 frames), and mux 10 s of sound with videoexport (align=trim). Running 121 frames at 12 fps and doubling "
    "to 24 fps with interpolate stretches ~5 s of motion over 10 s and plays the motion at half speed."
)
START_POSE = "This is the first frame of a film: everything is sharp, in place and just about to begin the movement."
REVIEW = {
    "vfx3d": "Check transparent edges, motion, loop seam and vector direction at game resolution.",
    "visual": "Silhouette, identity, anatomy, seams, mask edges and framing at game resolution.",
    "looklock": "Check approved references, style, palette, model, LoRA rights, seeds and overrides.",
    "sprites": "Alpha, pivot, foot contact, frame timing, blend and loop seam.",
    "spatial": "All sides, scale, geometry, rig, material, registration and camera limits.",
    "sound": "Pronunciation, clipping, cues, tail and loop in the mix.",
    "normalmap": "Heuristic height only. Check seams and green channel under moving light.",
    "litsprite": "Check silhouette, green channel and flicker under moving light. Painted shading remains.",
    "glbcheck": "Review topology, scale, pivots and action playback in the engine.",
    "subtitles": "Play cues with the approved take and check line breaks and timing.",
    "flipbook": "Check UV origin, alpha, blend, pivot and frame timing in the engine.",
    "animexport": "Play each state and facing. Check pivots, holds, event timing and root-motion deltas.",
    "wavcheck": "Audition mono and loop playback. The grid measures duration against a supplied tempo.",
    "animqa": "Inspect silhouettes at 1x and replay reported seams, contacts and timing at game speed.",
    "audioloop": "Audition multiple repeats for timing, clicks and changes in ambience.",
    "qacheck": "Review thresholds, excluded takes and the ranked sources against the brief. No automatic promotion.",
    "pixelize": "Check 1x grid alignment, silhouette, palette locks, clean binary alpha with zero halo, and 1px outline.",
    "dircheck": "Inspect silhouette height, ground pivots, mirror pairs, Oklab palette, normals, timing and cross-view identity.",
    "shadowproxy": "Check that the flat contact shadow lies under the feet and fades out softly. For 3D use inspect proxy silhouette, floor attachment at 45 and 85 degree light, and contact decal falloff.",
    "voxstack": "Inspect strip slices, interior fill, pitch/pivot, palette lock, and rotated previews.",
    "audiopack": "Check loudness, true peak and loop playback in the target engine.",
    "sfxvar": "Audition consecutive variations for repetition, pitch artifacts, clipping and level balance.",
    "uisound": "Audition the UI kit together for key consistency, crisp attacks, duration and peak headroom.",
    "audioqa": "Review WER, word timing, CLAP prompt match, LUFS/true peak and loop continuity.",
    "autotile": "Inspect shared edges, corner joins, lookup count and preview. For signatures check edge_checks and corner_overrides.",
}

# Minimal alternate briefs. The ordinary example remains the installation
# example and continues to drive the default way and its estimates.
ROUTE_EXAMPLES = {
    "repaint": {
        "named subject": {"input": "$source", "element": "cup", "prompt": "Glazed blue ceramic", "method": "surface"},
        "extend": {"input": "$source", "pad": [64, 0, 64, 0], "prompt": "Continue table and wall"},
    },
    "videocut": {
        "keep pieces": {"clips": ["$clip_a", "$clip_b"], "cuts": [
            {"clip": 0, "start": 0.1, "end": 0.9}, {"clip": 1, "end": 1.0}]},
    },
    "videofill": {
        "extend": {"input": "$clip", "pad": [64, 0, 64, 0]},
    },
    "video": {
        "from words directly": {"start": "words", "prompt": "A leaf drifts downriver"},
        "from existing picture": {"input": "$still", "prompt": "The leaf starts to drift"},
    },
    "music": {
        "instrumental": {"prompt": "Slow instrumental accordion", "seconds": 16},
        "song": {"prompt": "Quiet acoustic folk", "lyrics": "[Verse]\nDawn over the water", "seconds": 16},
    },
    "dialoguebank": {
        "two speakers": {"speakers": {"ada": {}, "lee": {}}, "lines": [
            {"id": "a", "speaker": "ada", "text": "Ready?"}, {"id": "b", "speaker": "lee", "text": "Yes."}]},
    },
    "lathe": {"coloured vase": {"profile": [[0, 0.15], [0.4, 0.3], [1, 0.12]], "body": "#7d3f2e"}},
    "branching": {"from a leafy branch": {"foliage": "$sprig", "shape": "tree", "height": 4}},
    "pixelicon": {"convert a drawing": {"input": "$icon"}},
}



def guide(kind):
    """The one page to read before using this kind."""
    if kind == "vfx3d":
        return "docs/artpipe/kinds/flipbook.md#blender-vfx-flipbooks"
    if kind == "multiview":
        return "docs/artpipe/workflows/images.md#multiview"
    if kind in {"cutout", "guidedvideo", "repaint", "segment", "textblock"}:
        return f"docs/artpipe/kinds/{kind}.md"
    if kind in registry.PLUGINS:
        if registry.hook(kind, "workbench"):
            from workbench_jobs import GUIDE, GUIDES as WORKBENCH_GUIDES

            return "docs/artpipe/" + WORKBENCH_GUIDES[kind] + ".md" if kind in WORKBENCH_GUIDES else GUIDE
        return registry.guide(kind)
    return f"docs/artpipe/{GUIDES.get(kind, 'kinds/' + kind)}.md"


def example_brief(goal):
    """A flow's example brief. The caller may bind or edit it, so it shares nothing with EXAMPLES."""
    brief = {"goal": goal, **deepcopy(EXAMPLES[goal])}
    if (first := FLOWS.get(goal, (goal,))[0]) in choice.KINDS:
        brief.update(picture_example(first))
    elif goal == "video":
        brief["picture"] = picture_example("image", size=False)     # the film sets the size
    return brief


def example(kind):
    """Explicit, typed example steps. Legacy placeholders bind via plan --inputs.

    The caller may bind or edit the step, so it shares nothing with the block's manifest."""
    step = {"kind": kind, "id": "asset", "seed": 17}
    if kind in registry.PLUGINS:
        return {**step, **deepcopy(registry.PLUGINS[kind]["example"]), **(picture_example(kind) if kind in choice.KINDS else {})}
    samples = {"input": "$source", "mask": "$mask", "prompt": "A ceramic cup",
               "text": "The recording is ready.", "parts": [{"input": "$image", "name": "part",
                  "at": [48, 48], "pivot": [8, 8], "keys": [{"frame": 0, "angle": 0}]}],
               "margins": [6, 4, 6, 4], "layers": ["$far", "$near"]}
    for key in contract.REQUIRED.get(kind, "").split():
        step[key] = samples.get(key, "$" + key)
    samples = {
        "audio": {"prompt": EXAMPLES["foley"]["prompt"]},
        "sfx": {"prompt": EXAMPLES["foley"]["prompt"]},
        "pose": {"prompt": "A knight in plain steel armour, full body", "pose": "walk"},
        "character": {"prompt": "A friendly mail courier in a navy cap and blue jacket, full body"},
        "portrait": {"prompt": "Head and shoulders of an old fisherman in a knitted cap"},
        "background": {"prompt": "A quiet harbour town at dawn, wooden boats and tiled roofs"},
        "illustration": {"prompt": "A fox reading a map under a street lamp, ink and watercolour"},
        "texture": {"prompt": EXAMPLES["material"]["prompt"]},
        "outpaint": {"prompt": "The same scene continues past the edges"},
        "img2img": {"prompt": "The same picture as a gouache painting"},
        "inpaint": {"prompt": "A small brass lantern", "method": "fill"},
        "music": {"prompt": EXAMPLES["score"]["prompt"]},
        "repair": {"mask": "$mask", "prompt": "Clean smooth surface like the area around it"},
        "atlas": {"input": "$frames"}, "layers": {"layers": ["$image"]},
        "atlaspack": {"input": "$frames"},
        "looklock": {"name": "subject", "model": "klein", "references": ["$source"]},
        "tile": {"input": "$source"},
        "tile3d": {"tile_size": 16, "tiles": [0, 1]},
        "retarget": {"library": "walk"},
        "qacheck": {"media": "image", "takes": {"a": "$source", "b": "$other"}},
        "parallax": {"depths": [2, 0]}, "particles": {"effect": "motes", "size": [96, 96], "count": 12, "fps": 12},
        "pixelize": {"size": 32, "palette": ["#234455", "#fedcba"], "upscale": 4},
        "glbcheck": {"max_triangles": 5000}, "flipbook": {"origin": "bottom-left"},
        "subtitles": {"format": "vtt"},
        "edit": {"engine": "klein", "prompt": "Make the jacket red. Keep everything else the same."},
    }
    step.update(samples.get(kind, {}))
    if kind in ("repair", "outpaint", "img2img"):
        step = choice.middle(kind, {**step, "engine": "sdxl"}, size=False)
    return {**step, **picture_example(kind)} if kind in choice.KINDS else step


def picture_example(kind, **options):
    """The model and settings an example brief names: Klein in the middle of what its liked pictures use."""
    return choice.middle(kind, {"engine" if kind in profiles.DRAW else "model": "klein" if kind != "pose" else "sdxl"}, **options)


def describe(kind, schema, *, hidden=None):
    if kind in registry.PLUGINS:
        return registry.detail(registry.PLUGINS[kind], hidden=hidden)
    # Keep the old field names intact while giving legacy brief authors usable types.
    types = {}
    for label, names in {
        "int": ("steps width height count padding columns samples resolution max_frames faces texture_size max_triangles "
                "amount grow beats_per_bar seed batch_size tries overlap feather directions rows alpha_threshold bars start_sample "
                "quantize max_influences proxy_resolution sample_rate bits channels no_repeat margin tile_size stair_count "
                "trim_alpha extrude cross_planes capsule_segments decal_size slices colors preview_scale multiplier clip_skip "
                "work_pixels seam_width box_choice"),
        "num": ("cfg strength denoise fps scale stl_scale lora_weight lora_clip_weight bpm seconds weight spacing figure_scale intensity radius crop offset_ms "
                "pixels_per_unit wall_height pitch yaw angle elevation distance ortho_scale shift target_fps fov near far split "
                "dolly border bevel blur stability ao_radius ao_strength roughness roughness_luma emissive_threshold rim_width "
                "ppu ortho_size thickness decal_softness decal_opacity decal_scale alpha_cutoff preview_squash peak_dbfs "
                "duration_scale brightness target_lufs true_peak_dbtp crossfade_ms normal_unit_tol loop_window_ms silence_threshold_dbfs"),
        "bool": ("cutout clean_haze key_holes restore_drawn plain_background preview loop remesh tileable invert require_animation require_skin allow_open strict_topology cloth defringe "
                 "sky_clip auto_map trim power_of_two allow_rotation lit solid mirror multiview identity_check strict normalize "
                 "smoothing lit_card fill_interior export_vox check_contacts transcribe spectrogram zsnr use_tuned_profile trim_start "
                 "added_words toon keep_source keep_unchanged seam_cut two_pass distill unload_idle outline_only pixel_art"),
        "path": "input mask protect reference control lora look image motion normal diorama depth transition contact_masks compare base",
        "list": "parts layers frames clips events loras regions proxies optical_sizes recolor views only transform",
        "bool|object": "consistency check_paste",
        "str[]": "cues sockets passes stems palette names", "path[]": "references normals optical_inputs",
        "object": "indexed prompt_recipe repose canvas cleanup",
        "num[]": "depths preview_angles weights", "int[]": "durations_ms", "int[4]": "pad",
        "num[3][]": "keypoints lights", "int[2]|null": "loop_samples", "num[2]": "pivot region",
        "int[2]": "size", "[left,top,right,bottom]": "margins",
        "hash|array|both": "texturepacker", "etc1s|uastc": "ktx2", "webp|avif[]": "image_formats",
        "quant|meshopt": "glbpack",
        "gray|reflect": "prefill",
    }.items():
        types.update(dict.fromkeys(names.split(), label))
    for key in schema["fields"]:
        if key.startswith(("min_", "max_")):
            types.setdefault(key, "num")
    types.update(height="int" if kind in contract.DRAW + ["pose", "edit", "video"] else "num")
    if kind in (*contract.DRAW, "pose", "edit"):
        types["size"] = "int|int[2]"
    types.update({
        "atlaspack": dict(input="directory|sequence", frames="image[]", max_size="int|int[2]"),
        "animqa": dict(input="image|directory|sequence|atlas", pivots="num[2][]", durations_ms="num[]",
                       ground_band_px="int", timing_tolerance_ms="num"),
        "animexport": dict(input="|".join(held.offered(["atlas", "dirsprite", "flipbook"], hidden)), image="image"),
        "audioloop": dict(input="audio", stems="audio[]", split="bool", overlap="bool", highpass_hz="num|auto"),
        "audiopack": dict(input="audio", reference="audio", formats="str[]", bits="16|24|float32", time_reference="int", channel_map="str[]"),
        "wavcheck": dict(input="audio", reference="audio"),
        "audioqa": dict(input="audio", max_clipped_samples="int", expected_frames="int",
                        expected_time_reference="int", expected_loop_samples="int[2]"),
        "sfxvar": dict(input="audio|audio[]", channels="int|source",
                       **dict.fromkeys("pitch_cents stretch eq_tilt_db transient_mix start_offset_ms gain_db".split(),
                                       "num|num[2]")),
        "uisound": dict(scale="str"),
        **{tool: dict(trim_db="num") for tool in ("sfx", "audio", "music")},
        "rig": dict(template="list", morph_targets="list", rigid_parts="object"),
        "retarget": dict(contacts="list", trim="num[2]", bone_map="object", root_motion="bool", fps="int"),
        "tile": dict(field="object", redraw="bool"),
        "dirsprite": dict(hdri="hdr", silhouette="image", lights="list", anchors="list", radial="num",
                          lens_mm="num", sensor_width_mm="num", eye_separation="num", hdri_strength="num", size="int|int[2]", start="int", end="int", frames="int", denoise="bool", pixelize="object",
                          poses="name -> joint -> XYZ degrees", clips="list", stride="int", directions="int"),
        "litsprite": dict(input="path|image[]", lights="list", tolerance="num", max_poor_fraction="num"),
        "diorama": dict(frames="int", fps="int", cuts="num[]", masks="image[]", threshold="int"),
        "video": dict(frames="int", work_pixels="int", retries="int"),
        "impostor": dict(size="int", grid="int"),
        "tile3d": dict(tiles="list", spacing="int"),
        "autotile": dict(feather="str", extrude="bool", spacing="int", tile_size="int|int[2]",
                         mode="edge16|blob47|custom", signatures="list", edge_sources="object", even_light="bool"),
        "shadowproxy": dict(alpha_threshold="num", normals="(image|null)[]"),
        "dircheck": dict(directions="int|str[]", mirror_pairs="(int[2]|str[2])[]", normals="path", fix_passes="int",
                         checks="str[]", tolerances="object", accept="str[]", removal="str",
                         masks="inventory|sam3|vlmsam", mask_threshold="num", mask_min_threshold="num"),
        "voxstack": dict(size="int|int[2]", palette="hex[]|path"),
        "multiview": dict(views="int", angles="num[]"),
        "edit": dict(reference_crops="str|list", box="int[4]", remove_target="path",
                     remove_belongs="str[]", spatial_hints="str[]", rejoin="path", outlines_from="path",
                     points="int[2]|int[2][]", negative_points="int[2]|int[2][]",
                     stays="int|str|int[4]|object|list", neighbours="int|str|int[4]|object|list",
                     goes_too="int|str|int[4]|object|list", drafts="list"),
    }.get(kind, {}))
    if kind == "meshprep":
        types.update(low="glb", cage="glb", pivot="num[3]", uv_set="int", uv_tile="int[2]",
                     bake_maps="list", decal="image")
        types.update(dict.fromkeys(contract.PROJECTION_LIMITS, "num"))
    if kind in profiles.REPAIR:
        info_pad = schema.get("help", {})
        schema = {**schema, "help": {**info_pad, "pad": "[left, top, right, bottom] px"}}
    if kind in ("upscale", *profiles.REPAIR):
        types.update(tile_size="int", context="int", overlap="int", target="int[2]", protect="path")
    if kind == "upscale":
        types.update(method="str", style="str", anchor="bool")
    if kind in ("edit", *profiles.REPAIR):
        types.update(crop_context="num", ramp="int", keep_backdrop="int", match_edge="int",
                     control="path", control_strength="num", hand_repair="bool|object")
    if kind in ("inpaint", "repair"):
        types.update(grain_patches="int[4][]")
    if kind == "pixelize":
        types.update(size="int|int[2]", palette="hex[]|path", upscale="int=1", colors="int=16", alpha_threshold="int=128")
    if kind == "qacheck":
        types.update(takes="name -> path", checks="metric -> limits", alpha_threshold="num")
    if kind == "particles":
        types.update(effect="motes|embers|burst|frost", preset="deprecated alias for effect",
                     palette="hex[3]", color="hex")
    if kind == "vfx3d":
        types.update(effect="smoke|fire|explosion|magic_ring|sparks",
                     preset="deprecated alias for effect",
                     palette="hex[3]", color="hex", camera="front|top", frames="int=8",
                     motion_vectors="bool", sim_resolution="int=32", resolution="int=64",
                     samples="int=16", density="num=0.8", blur="num=0", glow="num=0",
                     blend="normal|additive-src-alpha|additive|premultiplied|multiply|screen")
    if kind == "parallax":
        types.update(layers="png[]", depths="num[]", crop="num=1")
    if kind == "atlas":
        types.update(input="directory|frames.json", frames="image[]")
    if kind == "flipbook":
        types.update(origin="top-left|bottom-left", input="atlas.json")
    if kind == "subtitles":
        types.update(format="vtt|srt|ttml", input="cues.json", structured="bool", offset_ms="num", line_length="int")
    if kind == "normalmap":
        types.update(convention="opengl|directx", kernel="scharr|sobel", strength="num=2", depth="image", form="num=1")
    if kind == "vid2sheet":
        types.update(start="num", end="num", gamma="num", threshold="num", tolerance="num", loop_threshold="num",
                     corrections="image[]", correction_frames="int[]", edge_radius="int", spill="#rrggbb",
                     anchor="bottom-center|centroid|fixed", alpha="|".join(vid2sheet.ALPHA_MODES))
    for engine in schema.get("engines", {}).values():
        if "kind" not in engine or engine["kind"] not in registry.PLUGINS:
            continue
        for key, label in registry.compact(registry.PLUGINS[engine["kind"]], hidden=hidden)["types"].items():
            if key not in contract.FIELDS[kind].split() and key != "engine":
                types[key] = label
    info = {**schema, "types": {k: types.get(k, "str") for k in schema["fields"]}}
    if kind in ("sfx", "audio", "music"):
        info["field_hints"] = {"trim_db": "num dB (>= -120, < 0); one-shots only"}
    if kind == "litsprite":
        info["field_hints"] = {"lights": "[[x,y,z], ...] (3+ directions; method=photometric; matching images in input)"}
    if kind in shapes.LEGACY:
        info["nested"] = shapes.describe(shapes.LEGACY[kind])
    if "loras" in schema["fields"]:
        info.setdefault("nested", {})["loras"] = [{"file": "str", "weight": "num", "family": "str, only when the file does not say it"}]
    if kind in contract.DRAW:
        info["brief_defaults"] = drawing_defaults.facts()
        info["hard_construction"] = choice.construction_report()
        info["help"] = {"references": "Image paths for Klein. References can influence both subject and style.",
                        "regions": "List of {prompt, box|mask} areas for regional prompting (sdxl, klein, anime).",
                        "look": "Approved looklock.json locking model, LoRAs, seeds and references.",
                        "optical_sizes": "List square sizes or {size,inset?,offset?,foreground?,background?,mask?}.",
                        "optical_inputs": "Layer images numbered from 1. Also accepts input with optical_sizes without a prompt."}
    if kind in ("inpaint", "repair"):
        info["help"] = {"grain_patches": "Approved opaque [x,y,width,height] sample boxes at output size, at least 16x16. See grain.json for spectral joins."}
    if kind == "tile":
        info["help"] = {"input": "A regular texture may be cropped to whole repeats without repainting its pixels. Irregular textures keep their size and get a seam correction. See repeat-check.png.",
                        "redraw": "true: Klein generates the border anew with whole pieces instead of cutting it. Needs a card. Default false.",
                        "prompt": "With redraw: what the picture shows.", "model": "With redraw: a Klein variant."}
    if kind == "autotile":
        info["help"] = {
            "even_light": "Takes out light that falls off across a swatch and makes it repeat without a seam. For generated and photographed swatches.",
            "signatures": "Custom tiles [{edges:{N,E,S,W},mask?,variants?}]. Labels base, transition or edge_sources. Use a count or [{input?,transition?,mask?}] for variants.",
            "edge_sources": "Label to {input,side?}. Sample N/E/S/W of a matching neighbour, default N for horizontal and W for vertical.",
        }
    if kind in ("pixelize", "layers"):
        info["help"] = {"indexed": "Export shared-palette PNG cels. Set transparent and reserved slots."
                        + (" For lossy output set colors and alpha_threshold." if kind == "layers" else "")}
    if kind == "video":
        width, height = video.trained_size("ti2v")
        info["brief_defaults"] = {
            "start": START, "width": width, "height": height,
            "size_by_engine": {eng: list(video.trained_size(eng)) for eng in video.ENGINES},
            "step_vs_brief": ("A goal='video' brief without width, height or input delivers at the engine's trained "
                              "size (1280x704 on ti2v, 832x480 on vace/vace14/a14b). A raw kind='video' step in steps "
                              "defaults to 640x352 (sampled near work_pixels and downscaled unless input is given "
                              "without work_pixels)."),
        }
        info["help"] = {
            "frames": "4n+1 in 5..16381 (default 17 at 24 fps). Wan models are trained on ~5 s clips (up to ~121 frames at 24 fps, or 81 at 16 fps).",
            "ten_seconds": LONGER_FILM,
        }
    if kind == "interpolate":
        info["rife"] = interpolate.rife_status()
        info["help"] = {
            "rife": ("Runs Practical-RIFE 4.26 on the CPU (install with ./art setup --tools --stage rife). "
                     "Never falls back to frame blending; stops if RIFE is not installed."),
        }
    if conditions := {
        "atlas": {"input": "exclusive with frames"},
        "atlaspack": {"input": "exclusive with frames"},
        "rig": {"template": "exclusive with skeleton"},
        "diorama": {"proxies": "projection only, x for walls and y for ground"},
        "animexport": {"input": "atlas, flipbook or dirsprite JSON. Packed frames need source metadata and companion pages"},
        "animqa": {"columns": "raw sheet only", "contact_masks": "requires check_contacts"},
        "litsprite": {"lights": "photometric only", "bevel": "bevel only",
                      "engine": "depth only", "model,resolution,multiview": "depth with da3 or da3_mono only"},
        "pose": {"weight,denoise,reference_stage,reference_fit,role": "requires reference"},
    }.get(kind):
        info["conditions"] = conditions
    return info


PARKED = frozenset((
    "level sfxevents dirplay pixelcam lightprobes uimotion patchset pocatalog storyqa godotcheck "
    "camerapath steptime sceneqa panlimits bake poseseq delight ninepatch"
).split())


def check_parked(name):
    if isinstance(name, str) and name in PARKED:
        raise ValueError(f"{name} is not part of this release. ./art route lists what can be made")


UNSUPPORTED = {
    "live2d": "cutoutrig", "spine": "cutoutrig", "vector animation": "animexport",
    "live 2d": "cutoutrig", "animated svg": "animexport", "svg animation": "animexport",
}


def goal_name(goal, *, hidden=None, workbench=True):
    """Turn supported requests into the corresponding goal name."""
    if not isinstance(goal, str):
        return goal
    if workbench:
        from workbench_jobs import search

        if (found := search(goal)) and found[0] in registry.PLUGINS:
            if found[0] in (held.names() if hidden is None else hidden):
                raise held.Held(held.SAID)
            return found[0]
    words = " ".join(re.findall("[a-z0-9]+", goal.lower()[:256]))
    phrase = f" {words} "
    video = {"video", "clip", "footage", "film"} & set(words.split())
    if video and not re.search(r"\b(?:remove|erase|delete) (?:the |an? )?(?:audio|sound|noise|subtitles|background)\b", words):
        if (re.search(r"\b(?:remove|erase|take) .+\b(?:from|in|out of) "
                      r"(?:(?!(?:image|photo|and)\b)\w+ ){0,5}(?:video|clip|footage|film)\b", words)
                or re.search(r"\b(?:video object removal|object removal (?:in|from))\b", words)):
            return "videofill"
    if " cubism " in phrase or " rig " in phrase:
        return goal
    picture = " picture " in phrase or " image " in phrase
    moving_parts = any(f" {word} " in phrase for word in ("move in parts", "moves in parts", "parts that move"))
    if (words in ("live2d", "live 2d") or " living picture " in phrase or " layered animated splash " in phrase
            or (picture and moving_parts and not {"video", "mp4", "film", "clip"}.intersection(words.split()))
            or ((" live2d " in phrase or " live 2d " in phrase)
                and (picture or " splash " in phrase or " browser " in phrase))):
        return "livesplash"
    return goal


def unsupported(goal):
    if isinstance(goal, str):
        words = " ".join(re.findall("[a-z0-9]+", goal.lower()[:256]))
        for name, closest in UNSUPPORTED.items():
            if f" {name} " in f" {words} ":
                return closest
    return None


def goal_hint(step):
    """For a step whose kind is the name of a goal: the brief that does it."""
    kind = step.get("kind")
    if not isinstance(kind, str) or kind not in FLOWS or kind in held.names():
        return ""
    brief = {"goal": kind, **{key: value for key, value in step.items() if key not in ("id", "kind")}}
    return f". {kind} is a goal, planned on its own and not inside steps: " + json.dumps(brief, ensure_ascii=False)


def unknown_goal(goal):
    """Suggest catalog entries, never interpolate user text into the command."""
    check_parked(goal)
    if closest := unsupported(goal):
        error = ValueError(f"not supported; closest: {closest}")
        error.code, error.field = "not_supported", "goal"
        error.fix_cmd = f"./art route {closest}"
        return error
    words = re.findall("[a-z0-9]+", goal[:256].lower()) if isinstance(goal, str) else []
    compounds = {a + b for a, b in zip(words, words[1:])}
    terms = set(words) | compounds
    aliases = {
        "uikit": {"nineslice", "9slice", "9patch", "ui"},
        "fx": {"particleflipbook", "particlesflipbook", "embers", "burst"},
        "dialogue": {"speech", "tts", "kokoro", "webvtt"},
        "pixelize": {"palette", "pixelart"},
    }

    def score(name):
        if name in compounds or aliases.get(name, set()) & terms:
            return 2
        return max((SequenceMatcher(None, name, term).ratio() for term in terms), default=0)

    hidden = held.names()
    scores = {name: score(name) for name in (*FLOWS, *contract.FIELDS) if name not in hidden}
    goals = sorted(scores.keys() & FLOWS.keys(), key=scores.get, reverse=True)[:2]
    kinds = sorted(scores.keys() & contract.FIELDS.keys(), key=scores.get, reverse=True)[:2]
    best = max(goals + kinds, key=scores.get)
    error = ValueError(f"Unknown goal {repr(goal)[:80]}. Use a goal or step name.")
    error.code, error.field = "unknown_goal", "goal"
    error.valid = {"goals": goals, "kinds": kinds}
    # Use difflib's usual close-match cutoff for typos. For unrelated text
    # list the catalog instead of directing the user to an arbitrary goal.
    error.fix_cmd = "./art route" + (" " + best if scores[best] >= 0.6 else "")
    if terms & {"brief", "intake", "reference", "references"}:
        # Reference intake is a command, not a generation goal.
        error.fix_cmd = "./art describe brief"
    return error


def route(goal, kinds, routes, *, hidden=None):
    hidden = held.names() if hidden is None else hidden
    if goal in held.NAMES and goal in hidden:
        raise held.Held(held.SAID)
    if goal in held.INNER and goal in hidden:
        raise ValueError(held.INNER[goal])
    if goal is None:
        blocks, tools = block_jobs.listing(routes)
        blocks["combined jobs"] = {
            "chain_2d_character": "2D character with idle and walk",
            "chain_3d_character": "3D figure with bones and motion",
            "chain_game_pack": "prop sprite, sound effect, ambience and music",
            "chain_moving_picture": "layered still to video with depth and sound",
            "chain_music": "matching calm and tense loops",
            "chain_repair": "repair a picture and recording",
        }
        blocks["combined jobs"] = held.offered(blocks["combined jobs"], hidden)
        workflows = held.offered(list(chain_recipes.RECIPES), hidden)
        return {"ok": True, "next": "Route GOAL, then plan, doctor. Link steps with @id.",
                "blocks": blocks, "tools": tools, "workflows": " ".join(workflows),
                "all_kinds": "./art list"}
    if goal == "layers":
        info = route("layerise", kinds, routes, hidden=hidden)
        info["goal"] = "layers"
        info["brief"] = {**info["brief"], "goal": "layers"}
        info["guides"] = ["docs/artpipe/LAYERS.md", *[g for g in info["guides"] if g != "docs/artpipe/LAYERS.md"]]
        info["start"] = ("For one flat picture, split it into layers with layerise and read docs/artpipe/LAYERS.md first. "
                         "If you already have separate layer PNGs to pack into ORA or indexed cels, pass layers or use compose (docs/artpipe/kinds/layers.md).")
        return info
    request = goal
    if goal not in FLOWS and goal not in routes and goal not in chain_recipes.RECIPES:
        if linked := multi_route.match(goal, held.offered(routes, hidden)):
            return {"ok": False, "code": "unknown_goal", "fix_cmd": "./art route", **linked}
        goal = goal_name(goal, hidden=hidden)
    if goal in chain_recipes.RECIPES:
        return chain_recipes.route(goal, routes.keys())
    if goal not in FLOWS and goal not in routes:
        check_parked(goal)
        known_request = re.fullmatch(r"(?:native )?live ?2d(?: cubism)? (?:model|rig|project)", goal, re.IGNORECASE)
        if goal.casefold() in UNSUPPORTED or known_request:
            closest = unsupported(goal)
            return {"ok": False, "code": "not_supported", "goal": goal,
                    "error": f"not supported; closest: {closest}", "closest": closest}
        if re.fullmatch(r"[\w-]+", goal):
            typo = unknown_goal(goal)
            if typo.fix_cmd.startswith("./art route "):
                raise typo
        answer = route(None, kinds, routes, hidden=hidden)
        answer.pop("next")
        return {**answer, "ok": False, "code": "unknown_goal", "fix_cmd": "./art route",
                "error": "No Artpipe workflow matched this request. For media work, name the desired output and any source files."}
    first, fixed, follow = FLOWS.get(goal, (goal, {}, []))
    chain = [first] + [k for k, _, _ in follow]
    modules = list(dict.fromkeys(routes[k] for k in chain))
    schema = contract.describe(deprecations={first})[first]
    info = {
        "ok": True, "goal": goal, **{k: schema[k] for k in ("limitations",) if k in schema},
        **block_jobs.place(goal, hidden=hidden), "steps": chain,
        "required": schema["required"],
        "optional": [k for k in schema["fields"] if k not in fixed and k not in schema["required"]
                     and k not in chain[1:]],
        "guides": list(dict.fromkeys([GOAL_GUIDES[goal], *(guide(k) for k in chain[1:])] if goal in GOAL_GUIDES else (guide(k) for k in chain))),
        "review": [registry.PLUGINS[m.split(".")[1]]["review"] if m.startswith("capabilities.")
                   else REVIEW[m] for m in modules],
    }
    if flow.guided(goal, first):
        info = {"ok": True, "goal": goal, "read_first": flow.PATH, "eyes": flow.EYES, **info}
    if hint := block_jobs.INPUT_HINTS.get(goal):
        info["input_hint"] = hint
    if first == "mesh":
        info["required"] = ["input or front"]
    if first in (*profiles.IMAGE_KINDS, *profiles.AUDIO):
        info.update({key: schema[key] for key in ("default_engine", "choose_model", "tested") if key in schema})
        if "engine_if_set" in schema:
            info["engine_if_set"] = schema["engine_if_set"]
        if "engines" in schema:
            info["engines"] = schema["engines"]
    if goal in profiles.ALIASES:
        info["aliases"] = profiles.ALIASES[goal]
    elif goal in profiles.ALIAS_OF:
        tool = profiles.ALIAS_OF[goal]
        info["alias_for"] = {"kind": tool, **profiles.ALIASES[tool][goal]}
    if fixed:
        info["fixed"] = fixed
    if goal not in FLOWS:
        step = example(goal)
        if registry.hook(goal, "workbench"):
            from workbench_jobs import route_example

            step = route_example(request, goal, step)
            inputs = registry.PLUGINS[goal]["inputs"]
            slots = {owner[key]: role for owner, key, role in registry.inputs(step)
                     if role in inputs and isinstance(owner[key], str) and owner[key].startswith("$")}
            if slots:
                info["input_hint"] = "Replace " + ", ".join(
                    f"{slot} with {role.replace('_', ' ')} ({' or '.join(inputs[role]['types'])})"
                    for slot, role in slots.items()
                ) + "."
        info["brief"] = {"goal": goal, **{k: deepcopy(v) for k, v in step.items() if k not in ("kind", "id", "seed")}}
        info["job"] = {"steps": [step]}
        declared = contract.declaration(step, {})
        info["outputs"] = {"@asset" + ("/" + leaf if leaf else ""): media
                           for leaf, media in declared["outputs"].items()}
        for name, item in declared["named"].items():
            if name != "primary":
                info["outputs"].setdefault("@asset/" + name, item["type"])
        steps = [step]
    else:
        info["brief"] = example_brief(goal)
        steps = _chain(info["brief"], "asset", 17, finish=True)
        info["steps"] = [step["kind"] for step in steps]
    if goal in ROUTE_EXAMPLES:
        info["examples"] = {use: {"goal": goal, **fields} for use, fields in ROUTE_EXAMPLES[goal].items()}
    if goal == "dialogue":
        info["examples"] = {"two speakers": {"goal": "dialoguebank", **ROUTE_EXAMPLES["dialoguebank"]["two speakers"]}}
    if goal == "video":
        info["brief"] = example_brief(goal)
        steps = _chain(info["brief"], "asset", 17, finish=True)
        info.pop("job")
        info.update(steps=[step["kind"] for step in steps], start=START, longer_films=LONGER_FILM)
        info["optional"] = ["start", "picture", *info["optional"]]
        info["outputs"]["@asset_picture"] = "image"
        info["guides"].append(guide("image"))
    elif goal == "material":
        info["start"] = ("Set tileable: true when the generated texture should wrap. "
                         "Use tile to bring the seams of an existing texture together.")
    elif goal == "livesplash":
        effects = registry.hook("livesplash", "EFFECTS")
        info["start"] = ("Browser output. Use a layerset and map exact layer names to "
                         + " | ".join(effects) + ". For light that blinks, use glow. From one still first use layerise; "
                         "for MP4 and sound use chain_moving_picture.")
        info["guides"].append("docs/artpipe/workflows/images.md")
    elif goal == "layerise":
        info["start"] = ("Decide what must come apart and name it in elements. Run layerfind first to see and correct the proposal "
                         "(changes, tree). Then look at each layer and under it, and use redo only for what failed. "
                         "A carried item gets an elements entry with name, prompt and carried_by.")
        info["guides"].append("docs/artpipe/LAYERS.md")
    elif goal == "videofill":
        info["start"] = ("For removal from a fixed shot, use the example with the clip and a mask for the object and its shadow. "
                         "The example opts in to grow_shadow=true so the edit can follow shade beyond the mask. "
                         "Track the object and shadow with segment when they move. Describe only the background in prompt. "
                         "Set engine=cpu when the whole edit can be recovered from other frames.")
    elif goal == "repaint":
        info["start"] = ("Choose exactly one of element (name), mask, box or pad. Omit engine and settings to paint with the "
                         "model that made the picture. For surface, omit paint-only settings such as negative and denoise. intended_colours is optional and uses hex values.")
    elif goal == "litsprite":
        info["start"] = ("For one sprite, use input only. The default makes light-left.png and light-right.png. "
                         "Use lights only with method=photometric and matching photos.")
    elif goal in ("inpaint", "repair", "outpaint"):
        info["start"] = ("Use the example's selection. Omit engine and settings to repair with the model that made the picture. "
                         "pad is [left, top, right, bottom] in pixels.")
    elif goal in flow.GOALS:
        info["required"] = ["input", *flow.STAGES[goal]["name"]]
        info["start"] = (f"{flow.STAGES[goal]['changes']}. Leave engine, prompt and settings out: they come from the record of the picture. "
                         "./art next RUN/STEP shows the ranges for it.")
    elif goal == "music":
        info["required"] = [acestep.describe()["text"]]
        info["start"] = "Use prompt for sound and instruments; don't also send tags or style. Add lyrics only for a song."
    elif goal in ("ambienceloop", "foley", "fx"):
        info["start"] = "Use one goal brief, without a steps array. The finishing steps are automatic."
    elif goal == "vectorise":
        info["start"] = "Use the layered example for colour. With lineart or silhouette omit colors or set it to 1."
    elif goal == "videocut":
        info["start"] = "Use cuts in order. clip is a zero-based index in clips. Times are seconds; omit unused times."
    elif goal == "refset":
        info["start"] = "Start with the sample style and change the description. Use images=[\"group:body\"] for full-body views only."
    elif goal == "lathe":
        info["required"] = ["profile or parts"]
        info["start"] = "For a one-piece vase, use profile and body as a hex colour. Omit parts and materials."
    elif goal == "branching":
        info["start"] = "For a tree from one leaf picture use foliage. Omit guide unless supplying a list of vine points."
    elif goal == "uisound":
        info["start"] = "Default makes click, confirm and error cues. Omit style unless choosing a synthesis type."
    elif goal in ("voice", "dialogue"):
        info["start"] = "Non-English needs engine=qwen. For separate voices and files use dialoguebank."
    info["bundle"] = bundle_files(steps)
    if (any(k in kinds.get("visual", ()) or k in profiles.IMAGE_KINDS for k in chain)
            or any(Path(leaf).suffix.lower() in {".png", ".webp", ".jpg", ".avif"}
                   for leaves in info["bundle"].values() for leaf in leaves)):
        info["review"].append(flow.EYES)
    needs = resources(steps)
    server = any(name.startswith("comfy/") for name in needs)
    info["requires"] = {"cpu": True, "gpu": server or "qwen-cuda" in needs or "cuda" in needs or "mvadapter" in needs,
                        "server": "comfyui" if server else None, "backends": needs}
    if first in registry.PLUGINS:
        conditions = registry.hook(first, "CONDITIONS") or {}
        if "resources" in conditions:
            info["requires"]["when"] = conditions["resources"]
    if follow:
        info["nested"] = {k: [f for f in contract.FIELDS[k].split() if f != "input"]
                          for k, _, _ in follow if contract.FIELDS[k] != "input"}
    if goal == "score":
        info["required"] += ["bpm", "bars"]
        info["optional"] = [f for f in info["optional"] if f not in
                            ("bpm", "seconds", "mode", "input", "region", "stems", "device", "instruction")] + ["tempo_suffix"]
        info["defaults"] = {"beats_per_bar": 4, "tempo_suffix": SCORE_TEMPO_SUFFIX}
        info.pop("nested")
    if first in ("music", "audio"):
        info["text"] = "prompt (or tags or style for ACE-Step engines)"
    if goal in ("score", "foley", "ambienceloop"):
        if goal == "ambienceloop":
            info["optional"].remove("loop")
        else:
            info["optional"].append("audioloop")
        info.setdefault("nested", {})["audioloop"] = ["crossfade_ms"]
    if goal in AUDIO_GOALS:
        info["optional"].append("audiopack")
        info.setdefault("nested", {})["audiopack"] = [f for f in contract.FIELDS["audiopack"].split() if f not in ("input", "reference")]
    if goal in NEXT_STEPS:
        info["next_steps"] = deepcopy(NEXT_STEPS[goal])
    if goal in finishing.GOALS:
        info["finishing"] = finishing.route()
        if first in profiles.DRAW:
            info["added_wording"] = drawing_defaults.facts()
            info["optional"].append("subject_group")
    if goal in ("image", "icon"):
        info["required"] = ["prompt or input with optical_sizes"]
        info["requires"]["when"] = {"input with optical_sizes and no prompt": "CPU via uikit layout_only"}
    if first in ("atlas", "atlaspack", "layers"):
        info["required"] = ["input or " + ("layers" if first == "layers" else "frames")]
    if first == "edit" or first in profiles.REPAIR:
        info["required"] = list(info["required"])
        info["required"][0] = "input or look with a reference"
    if first == "particles":
        info["effects"] = list(sprites.PARTICLE_EFFECTS)
    if goal == "fx":
        info["optional"].append("engine")
        info["engines"] = ["particles", "vfx3d"]
        info["engine_fields"] = {name: contract.FIELDS[name].split() for name in info["engines"]}
        info["vfx3d"] = {"effects": list(vfx3d.EFFECTS), "fields": contract.FIELDS["vfx3d"].split()}
    if first == "vfx3d":
        info["effects"] = list(vfx3d.EFFECTS)
    if first in ("pose", "edit"):
        from pose_lib import POSES
        info["poses"] = list(POSES)
    if first == "pose":
        info["controlnets"] = profiles.CONTROL_TYPES
        info["defaults"] = schema["defaults"]
    if first in ("layerise", "layerfind", "partsplit", "layeredge", "layerorder", "layershadow",
                 "layerwork", "layerfill", "layerclean", "layerexport", "livesplash", "cutoutrig"):
        if "docs/artpipe/LAYERS.md" not in info["guides"]:
            info["guides"].append("docs/artpipe/LAYERS.md")
    if first in registry.PLUGINS:
        extras = registry.hook(first, "route")
        if extras:
            info.update(extras())
    model_steps = [k for k in chain if k in profiles.IMAGE_KINDS]
    if model_steps:
        info["model_selection"] = {
            "steps": model_steps,
            "shortlist": f"./art models --for {goal}",
            "compare": "./art tune --compare A B --plan-only",
        }
    return info


def backend(j):
    """Resource grouping key, independent of server state."""
    k = j["kind"]
    if isinstance(j, registry.CPUFill):
        return "cpu"
    if k == "edit" and (j.get("rejoin") and not j.get("redraw") or j.get("outline_only")):
        import remove_shared
        return "sam3" if remove_shared.needs_finder(j) else "cpu"
    if k == "edit" and (j.get("edit_model") or j.get("drafts") or j.get("redraw")):
        import layer_steps
        import remove_shared
        if drawn := remove_shared.models(j):
            return layer_steps.shared_fill_spec(drawn[0])["broker_group"]
    if "recolor" in j or (k == "edit" and {"transform", "repose", "canvas", "cleanup"} & j.keys()):
        return "cpu"
    if k == "multiview":
        return "mvadapter"
    if k == "upscale":
        import upscale
        if upscale.cpu_engine(j):
            return "cpu"
    if k == "depth" and depth_map.small(j):
        return "cpu"
    if k in registry.PLUGINS:
        return registry.needs(j)["group"]
    if k == "diorama" and not j.get("preview", True):
        models = list(contract.diorama.models(j))
        if models:
            return "comfy/" + models[-1]
    if k == "glbcheck" and j.get("compare") and not j["compare"].lower().endswith(".vrm"):
        return "blender"
    if k in ("vfx3d", "meshprep", "dirsprite", "impostor", "rig", "retarget") or (k == "diorama" and j.get("preview", True)):
        return "blender"
    if k == "voxstack":
        return "cpu" if str(j.get("input", "")).lower().endswith(".vox") else "blender"
    if k == "tile" and j.get("redraw"):
        return "comfy/klein"
    if k == "video":
        return "comfy/wan"
    if k == "litsprite":
        return "comfy/depth" if litsprite.engine(j) in ("da3", "da3_mono") else "cpu"
    if k in ("music", "audio") and acestep.is_ace(j):
        return "comfy/acestep" if acestep.edit_mode(j) == "generate" else "acestep-edit"
    if k in contract.DRAW + profiles.REPAIR:
        model = j.get("engine", profiles.default_engine(j))
    elif k in ("pose", "edit"):
        model = j.get("engine", "klein") if k == "edit" else "sdxl"
    elif k == "audio":
        model = profiles.model_id(j)
    elif k == "mesh":
        if j.get("loading") == "lean":
            return "cuda"
        model = profiles.model_id(j)
    elif k in ("depth", "upscale", "music", "sfx"):
        model = k
    else:
        return "cpu"
    return "comfy/" + model


def _film(settings, base, seed):
    """A video brief: generate the opening picture, then film it, or film straight from the words."""
    start, picture = settings.pop("start", None), settings.pop("picture", None)
    film = {"id": base, "kind": "video", "seed": seed}
    if not (settings.keys() & {"width", "height"}) and "input" not in settings:
        film["width"], film["height"] = video.trained_size(settings.get("engine", "ti2v"))
    film.update(settings)
    if start is not None and (not isinstance(start, str) or start not in START):
        raise ValueError("start must be picture (generate the opening frame) or words (no picture step). For a saved opening frame, set input to its path and omit start and picture.")
    if "input" in settings:
        if start is not None or picture is not None:
            raise ValueError("input is the opening picture already. Leave out start and picture")
        return [film]
    if start == "words":
        if picture is not None:
            raise ValueError("picture needs start=picture")
        return [film]
    if picture is None:
        picture = {}
    if not isinstance(picture, dict) or {"input", "id", "kind", "seed", "width", "height"} & picture.keys():
        raise ValueError("picture expects an object with the options of an image step, e.g. {\"prompt\": \"A quiet bay\"}. For an existing opening frame, use input at the top level and omit picture and start.")
    video.validate({k: v for k, v in film.items() if k != "seed"})
    prompt = film.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        prompt = prompt.rstrip()
        prompt += (" " if prompt.endswith((".", "!", "?")) else ". ") + START_POSE
    size = {**video.DEFAULTS, **film}
    film.setdefault("work_pixels", video.work_pixels(film))
    width, height = video.work_size({**size, "work_pixels": film["work_pixels"]})
    still = {"id": finishing.step_id(base, "picture"), "kind": "image", "seed": seed,
             "prompt": prompt, "width": width, "height": height, **picture}
    film["input"] = "@" + still["id"]
    return [still, film]


def _layer_file(value):
    """Whether this input is already a file of layers, by its name or, for an output of an earlier run, by its recorded type."""
    if not isinstance(value, str):
        return False
    try:
        if artifacts.external(value):
            from runs import Bindings
            bindings = Bindings(paths.code_root, paths.runtime_home)
            bindings.bind(value)
            return contract.reference(value, bindings.used)[1] in ("ora", "layout")
    except (OSError, ValueError, KeyError):
        return False        # the check of the job says what is wrong with it
    return value.lower().endswith((".ora", ".json"))


def _chain(spec, base, seed, *, finish=False):
    settings = dict(spec)
    request = settings.pop("goal", None)
    goal = goal_name(request)
    if isinstance(goal, str) and registry.hook(goal, "workbench"):
        from workbench_jobs import search

        if (found := search(request)) and "mode" in found[1]:
            settings.setdefault("mode", found[1]["mode"])
    if not isinstance(goal, str) or goal not in (*FLOWS, *contract.FIELDS):
        raise unknown_goal(goal)
    first, fixed, follow = FLOWS.get(goal, (goal, {}, []))
    if goal in profiles.DRAW and "prompt" not in settings and "optical_sizes" in settings:
        first, fixed = "uikit", {"layout_only": True, "margins": [0, 0, 0, 0]}
    if goal == "layers" and not {"layers", "indexed", "size"} & settings.keys() and not _layer_file(settings.get("input")):
        first = "layerise"
    if "finish" in settings and goal not in finishing.GOALS:
        raise ValueError(f"Omit finish for {goal}; this goal has no optional finishing stage.")
    finish_options = finishing.settings(goal, settings)
    subject = settings.pop("subject_group", None) if goal in finishing.DRAW_GOALS else None
    if subject is not None and (not isinstance(subject, str) or subject not in drawing_defaults.KLEIN_WORDING["subject"]):
        raise ValueError("subject_group must be one of " + ", ".join(drawing_defaults.KLEIN_WORDING["subject"]))
    if goal == "turntable" and "bake" in settings:
        check_parked("bake")
    if "kind" in settings:
        raise ValueError("Use goal in a brief, kind in a step")
    if goal == "fx":
        first = settings.pop("engine", first)
        if first not in ("particles", "vfx3d"):
            raise ValueError("fx engine must be particles or vfx3d")
    if goal == "score":
        if {"seconds","wavcheck"} & settings.keys():
            raise ValueError("score computes seconds and wavcheck from bars and bpm")
        bars, bpm = settings.pop("bars",None), settings.pop("bpm",None)
        meter = settings.pop("beats_per_bar",4)
        tempo_suffix = settings.pop("tempo_suffix", SCORE_TEMPO_SUFFIX)
        if not isinstance(tempo_suffix, str):
            raise ValueError("tempo_suffix must be text")
        if type(bars) is not int or bars<1 or not contract.number(bpm) or not 0<bpm<=1000 or type(meter) is not int or not 1<=meter<=32:
            raise ValueError("score needs positive whole bars, bpm in (0,1000] and beats_per_bar in 1..32")
        ace = acestep.is_ace(dict(settings, kind="music"))
        field = next((k for k in ("prompt", "tags", "style") if k in settings), "prompt")
        if not isinstance(settings.get(field), str) or not settings[field].strip():
            raise ValueError("score needs a music prompt")
        settings.update(seconds=60*bars*meter/bpm, wavcheck={"bpm":bpm,"beats_per_bar":meter,"loop":True})
        if ace:
            settings.update(bpm=bpm, beats_per_bar=meter)
        settings[field] += (tempo_suffix.replace("{bpm}", str(bpm))
                            .replace("{meter}", str(meter))
                            .replace("{beats_per_bar}", str(meter))
                            .replace("{bars}", str(bars)))
    looping = goal == "ambienceloop" or (goal in ("score", "foley") and "audioloop" in settings)
    if looping:
        from audioloop import render_options
        if settings.get("trim_start"):
            raise ValueError("trim_start is for one-shots. Loops keep their length")
        if settings.get("trim_db") is not None:
            raise ValueError("trim_db is for one-shots. Loops keep their length")
        if settings.pop("loop", True) is not True:
            raise ValueError("audioloop conflicts with loop=false")
        grid = {"bars": bars, "bpm": bpm, "beats_per_bar": meter} if goal == "score" else None
        asked_loop_s = settings.get("seconds", 3)
        settings["seconds"], settings["audioloop"] = render_options(
            asked_loop_s, settings.get("audioloop", {}), grid)
        if settings.get("engine") == "moss" and settings["seconds"] > 30:
            from audioloop import DEFAULTS as AL_DEFAULTS
            xfade_ms = settings["audioloop"].get("crossfade_ms", AL_DEFAULTS["crossfade_ms"])
            xfade_s = xfade_ms / 1000.0
            max_loop_s = math.floor(((30.0 - xfade_s) / 2.0) * 100.0 + 1e-9) / 100.0
            raise ValueError(
                f"MOSS {goal} of {asked_loop_s:g} s needs a {settings['seconds']:g} s take "
                f"(over MOSS's 30 s cap); longest MOSS loop at {xfade_ms:g} ms crossfade is "
                f"{max_loop_s:g} s (or omit engine for Stable Audio 3)."
            )
        # Keep the raw take separate. Only the extracted loop goes to QA and delivery.
        fixed, follow = FLOWS["ambienceloop"][1:]
        if goal == "score":
            fixed = {**fixed, "ending": "cut"}  # an ending would only shorten the bed
    if goal == "dialogue" and "engine" not in settings:
        speaker = str(settings.get("voice", "")).lower()
        directed = settings.get("instruction") or str(settings.get("language","English")).lower() != "english"
        if directed or speaker in {v.lower() for v in contract.SPEAKERS}:
            settings["engine"] = "qwen"
    for key, value in fixed.items():
        if key in settings and settings[key] != value:
            raise ValueError(f"{goal} sets {key}={value}. Use {first} directly to override")
    if goal in flow.GOALS:
        chain = flow.chain(goal, settings, base, seed)
        for step in chain:
            registry.select_engine(step)
        if any(isinstance(owner[key], str) and owner[key].startswith("@") and not artifacts.external(owner[key])
               and owner[key] != "@" + chain[0]["id"] for step in chain for owner, key in contract.paths(step)):
            raise ValueError("Briefs are independent. Use steps for explicit @references")
        return chain
    if goal in _REMOVED_NESTED:
        if bad := [k for k in _REMOVED_NESTED[goal] if k in settings]:
            raise ValueError(
                f"{goal} stops after its {first} step so you can inspect the result first; "
                f"remove {', '.join(bad)} and run the follow-up step separately or link steps with @id"
            )
    if goal == "videosprite":
        if settings.get("start") == "picture" or "picture" in settings:
            raise ValueError("videosprite runs only video. Generate the opening picture separately, then pass it as input.")
        if "input" not in settings:
            settings.setdefault("start", "words")
    if goal == "video" or goal == "videosprite":
        chain = _film(settings, base, seed)
        for step in chain:
            registry.select_engine(step)
        if any(isinstance(owner[key], str) and owner[key].startswith("@") and not artifacts.external(owner[key])
               and owner[key] != "@" + chain[0]["id"] for step in chain for owner, key in contract.paths(step)):
            raise ValueError("Briefs are independent. Use steps for explicit @references")
        return chain
    chain = [{"id": base, "kind": first, "seed": seed}]
    if goal in AUDIO_GOALS and "audiopack" in settings:
        follow = [*follow, ("audiopack", 1 if looping else 0, "")]
    for k, src, suffix in follow:
        opts = settings.pop(k, {})
        if not isinstance(opts, dict) or {"input","id","kind","seed"} & opts.keys():
            raise ValueError(f"{goal}.{k} expects settings without input/id/kind/seed")
        if goal in ("foley", "ambienceloop") and k == "wavcheck":
            opts = {"loop": looping or settings.get("loop", False), **opts}
        if k == "glbcheck" and chain[src]["kind"] == "mesh":
            source_opts = settings if src == 0 else chain[src]
            if source_opts.get("allow_open"):
                opts = {"allow_open": True, **opts}
        chain.append({"id": f"{base}_{k}", "kind": k, "seed": seed,
                      "input": "@" + chain[src]["id"] + suffix, **opts})
    chain[0].update(settings, **fixed)
    if isinstance(chain[0].get("engine"), str) and chain[0]["engine"].startswith("graph:"):
        from user_extensions import lower_graph
        chain[0] = lower_graph(chain[0])
    registry.select_engine(chain[0])
    if any(isinstance(owner[key], str) and owner[key].startswith("@") and not artifacts.external(owner[key])
           for owner, key in contract.paths(chain[0])):
        raise ValueError("Briefs are independent. Use steps for explicit @references")
    if goal in finishing.DRAW_GOALS:
        drawing_defaults.apply(chain[0], subject)
    if finish and goal in finishing.GOALS:
        finishing.append(chain, finish_options, backend)
    return chain


def check_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative 63-bit integer")
    return seed


def expand(doc):
    """Only schedule independent briefs. Explicit step lists keep their order."""
    return contract.filled(_expand(doc))


def _expand(doc):
    held.refuse(held.named(doc))
    if isinstance(doc, dict):
        if isinstance(doc.get("goal"), str) and doc["goal"] in chain_recipes.RECIPES:
            return chain_recipes.expand(doc, contract.FIELDS.keys())
        # Video and LoRA briefs also use a scalar steps field for iteration count.
        if "goal" in doc and isinstance(doc.get("steps"), list):
            raise ValueError("Use a goal brief without a steps array, or remove goal and give each array item a kind and id. A numeric steps field can set iterations where supported.")
        check_parked(doc.get("kind"))
        if isinstance(doc.get("steps"), list):
            for step in doc["steps"]:
                if isinstance(step, dict):
                    if "goal" in step and "kind" not in step:
                        raise ValueError("Inside steps, use kind and an id. Read docs/artpipe/CHAINING.md for @id inputs.")
                    check_parked(step.get("kind"))
    if not isinstance(doc, dict) or ("steps" in doc and "goal" not in doc):
        return flow.take(doc)
    if "kind" in doc and "goal" not in doc:
        job = {"steps": [{"id": "asset", "seed": 17, **doc}]}
        error = ValueError("A bare step needs a steps array. Use goal for a brief.")
        error.field = "steps"
        error.code = "missing_steps"
        error.fix_cmd = "./art plan " + shlex.quote(json.dumps(job, separators=(",", ":")))
        raise error
    if "assets" in doc:
        extra = set(doc) - {"name", "description", "seed", "goal", "assets"}
        if extra:
            raise ValueError(f"Unexpected batch fields {sorted(extra)}")
        batch = doc["assets"]
        if not isinstance(batch, list) or not batch:
            raise ValueError("assets must be a nonempty list")
        top_goal = doc.get("goal")
        if top_goal is not None and not isinstance(top_goal, str):
            raise ValueError("goal must be a string")
        job = {k: v for k, v in doc.items() if k not in ("assets", "goal")}
    else:
        batch = [doc]
        top_goal = None
        job = {}
    start = check_seed(doc.get("seed", 42))
    chains = []
    briefs = {}
    saw = {}
    for i, row in enumerate(batch, 1):
        if not isinstance(row, dict):
            raise ValueError("Expected an object per asset")
        if top_goal is not None:
            row = {"goal": top_goal, **row}         # the kept brief names its goal too
        spec = dict(row)
        base = spec.pop("id", "asset" if len(batch) == 1 else f"asset{i}")
        if not isinstance(base, str):
            raise ValueError("id must be a string")
        seed = check_seed(spec.pop("seed", start))
        said = spec.pop("saw", None)
        n = spec.pop("variants", 1)
        if type(n) is not int or not 1 <= n <= 64:
            raise ValueError("variants must be an integer in 1..64 per brief")
        for index in range(n):
            chain = _chain(spec, base if n == 1 else f"{base}_{index+1:02d}", check_seed(seed + index), finish=True)
            if "look" in spec and "seed" not in row and n == 1:
                chain[0].pop("seed")  # Inherit from a fixed look or the job after binding.
            if n > 1 and backend(chain[0]) in ("kokoro", "cpu", "blender") and chain[0]["kind"] not in ("particles", "vfx3d", "sfxvar", "uisound"):
                raise ValueError("Use variants for seeded generators. Vary settings explicitly for deterministic steps")
            chains.append(chain)
            if said is not None:
                saw[base if n == 1 else f"{base}_{index+1:02d}"] = said
            briefs.update({step["id"]: row for step in chain})
        start += n
    # Keep the first occurrence order of backends in each stage. The same
    # stage never depends on another asset in the batch.
    steps = []
    for level in range(max(map(len, chains))):
        groups = {}
        for chain in chains:
            if level < len(chain):
                step = chain[level]
                groups.setdefault((backend(step),step.get("variant",step.get("model"))), []).append(step)
        for group in groups.values():
            steps.extend(group)
    return {**job, "steps": steps, "briefs": briefs, **({"saw": saw} if saw else {})}



def resources(steps):
    names = {}
    for j in steps:
        group = backend(j)
        if j["kind"] == "diorama":
            names["blender" if j.get("preview", True) else "cpu"] = None
        else:
            names[group] = None
        if j["kind"] in registry.PLUGINS:
            for extra in registry.PLUGINS[j["kind"]]["backend"].split("+")[1:]:
                if extra != "comfy" or (group not in ("cpu", "cuda") and not group.startswith("comfy/")):
                    names[extra] = None
        if j["kind"] == "diorama":
            for model in contract.diorama.models(j):
                names["comfy/" + model] = None
        if j["kind"] == "videofill" and j.get("engine") == "still":
            names["comfy/klein"] = None
        if j["kind"] == "refsheet":
            from capabilities.refsheet.plan import dependency_steps

            names.update(dict.fromkeys(resources(dependency_steps(j))))
        if (j["kind"] == "mesh" and j.get("loading") != "lean") or (j["kind"] == "litsprite" and j.get("preview")):
            names["blender"] = None
        if profiles.needs_cutout(j):
            names["comfy/cutout"] = None
    return list(names)


# Representative required nodes per active model family. Further graph
# constraints are authoritatively checked by ComfyUI at submission.
NODES = {
    "wan":"UNETLoader CLIPLoader VAELoader CLIPTextEncode ModelSamplingSD3 Wan22ImageToVideoLatent KSampler VAEDecode SaveAnimatedPNG",
    "lora":"LoraLoaderModelOnly",
    "zimage":"KSampler UNETLoader CLIPLoader VAELoader EmptySD3LatentImage ModelSamplingAuraFlow ConditioningZeroOut",
    "anime":"KSampler UNETLoader CLIPLoader VAELoader",
    "sdxl":"KSampler CheckpointLoaderSimple",
    "klein":"UNETLoader CLIPLoader VAELoader ReferenceLatent Flux2Scheduler EmptyFlux2LatentImage SamplerCustomAdvanced",
    "qwenedit":"UNETLoader CLIPLoader VAELoader LoraLoaderModelOnly ModelSamplingAuraFlow CFGNorm FluxKontextImageScale "
                "TextEncodeQwenImageEditPlus FluxKontextMultiReferenceLatentMethod ReferenceLatent EmptySD3LatentImage KSampler",
    "pose":"ControlNetLoader ControlNetApplyAdvanced",
    "xinsir-union":"SetUnionControlNetType",
    "reference_pad":"PrepImageForClipVision",
    "regions":"ConditioningSetArea ConditioningCombine",
    "region_masks":"ImageToMask ConditioningSetMask ConditioningCombine",
    "texture":"SeamlessTilingVAE",
    "texture_attention":"SeamlessTiling",
    "reference":"IPAdapter IPAdapterUnifiedLoader",
    "upscale":"UpscaleModelLoader ImageUpscaleWithModel",
    "depth":"LoadDA3Model DA3Inference DA3Render",
    "music":"CheckpointLoaderSimple CLIPLoader KSampler EmptyLatentAudio VAEDecodeAudio SaveAudio",
    "acestep":"CheckpointLoaderSimple TextEncodeAceStepAudio1.5 ConditioningZeroOut ModelSamplingAuraFlow "
              "EmptyAceStep1.5LatentAudio KSampler VAEDecodeAudio SaveAudio",
    "sfx":"CheckpointLoaderSimple CLIPLoader KSampler EmptyLatentAudio VAEDecodeAudio SaveAudio",
    "pixal3d":"Pixal3DMultiViewConditioning Trellis2ShapeStage VaeDecodeShapeTrellis Load3DAdvanced Get3DComponents SaveGLB",
    "mesh":"Trellis2Conditioning Trellis2ShapeStage VaeDecodeShapeTrellis Load3DAdvanced Get3DComponents SaveGLB",
}

for _name, _row in repair_families.PICTURES.items():
    NODES[_name] = " ".join(filter(None, (
        "KSampler", *(("CheckpointLoaderSimple",) if "checkpoint" in profiles.BASE[_name] else ("UNETLoader", "CLIPLoader", "VAELoader")),
        _row["latent"], _row.get("shift"), "FluxGuidance" if "guidance" in _row["takes"] else None,
        "ConditioningZeroOut" if _row.get("zero_negative") else None)))


def plugin_needs(steps):
    if steps is None:
        return list(spec["needs"] for spec in registry.PLUGINS.values())
    return [registry.needs(s) for s in steps if s["kind"] in registry.PLUGINS]


def runtime_packages(steps):
    """Python imports needed in the runner, separate from planning and worker environments."""
    kinds = set(contract.FIELDS) if steps is None else {s["kind"] for s in steps}
    skeleton = steps is None or any(map(contract.generates_skeleton, steps))
    packages = []
    kinds -= registry.PLUGINS.keys()
    if kinds - {"subtitles", "wavcheck", "audioqa", "audiopack", "audioloop", "sfxvar", "uisound", "audio", "music", "sfx", "looklock", "qacheck"} or (
        steps is not None and any((s["kind"] == "qacheck" and s.get("media") != "audio") or
                                      (s["kind"] == "audioqa" and s.get("spectrogram")) or
                                      (s["kind"] == "looklock" and s.get("references")) for s in steps)
    ):
        packages.append("PIL")
    numeric = {"layers", "tile", "normalmap", "litsprite", "pixelize", "autotile", "vid2sheet", "multiview", "animqa", "qacheck", "atlaspack", "glbcheck", "mesh", "meshprep", "rig", "retarget",
               "video", "interpolate", "audio", "music", "sfx", "wavcheck", "audioqa", "audiopack", "audioloop", "sfxvar", "uisound", "dirsprite", "dircheck", "diorama", "shadowproxy", "impostor", "voxstack", "tile3d", "parallax"}
    if (skeleton or kinds & (contract.SHEETS | numeric)
            or any("recolor" in s or {"transform", "repose", "canvas", "cleanup"} & s.keys() or "views" in s or "base" in s or s.get("prefill") == "reflect" or s.get("tileable")
                   for s in steps or [])):
        packages.append("numpy")
    if steps is not None and any(
        (s["kind"] == "dircheck" and s.get("identity_check"))  # sam3/vlmsam masks run in ComfyUI's Python
        or bool(s.get("consistency"))
        for s in steps
    ):
        packages.extend(["torch", "safetensors"])
    if steps is None or any((s["kind"] == "dirsprite" and s.get("poses")) or
                            (s["kind"] == "retarget" and s.get("contacts")) or
                            (s["kind"] == "tile" and "field" not in s) for s in steps):
        packages.append("scipy")
    if steps and any("optical_sizes" in s or "indexed" in s for s in steps):
        packages.append("numpy")
        if any("optical_sizes" in s for s in steps):
            packages.append("scipy")
    if steps and any(s["kind"] in profiles.REPAIR and profiles.repair_mode(s) == "inpaint" and "grain_patches" in s for s in steps):
        packages.extend(["numpy", "cv2"])
    # pose edits (pose_edits.py), crop paste options (element_crop.py) and hand_repair run in the runner
    for s in steps or []:
        if s["kind"] != "edit" and s["kind"] not in profiles.REPAIR:
            continue
        if s["kind"] in profiles.REPAIR:
            import repaint

            if repaint.repair_recipe(s) is not None:
                packages.extend(["numpy", "scipy", "cv2"])
        if {"canvas", "keep_backdrop"} & s.keys():
            packages.append("numpy")
        if {"repose", "cleanup", "ramp", "match_edge", "reference_crops", "max_leak", "check_paste"} & s.keys():
            packages.extend(["numpy", "scipy"])
        if (isinstance(s.get("repose"), dict) and s["repose"].get("align")) or "match_edge" in s or (
                isinstance(s.get("cleanup"), dict) and s["cleanup"].get("halo")):
            packages.extend(["numpy", "cv2"])
        if s.get("hand_repair"):
            packages.extend(["numpy", "scipy", "cv2", "skimage", "mediapipe"])
    if steps is None:
        packages.append("onnxruntime")
    if skeleton or {"litsprite", "animqa"} & kinds or any(
            (s["kind"] == "tile" and "field" in s)
            or (s["kind"] == "dirsprite" and s.get("radial"))
            or (s["kind"] == "vid2sheet" and contract.soft_matte.enabled(s))
            or ("views" in s or "base" in s or s.get("normalize") or s.get("consistency"))
            for s in (steps or [])):
        packages.append("cv2")
    for req in plugin_needs(steps):
        packages.extend(req.get("packages", []))
    return list(dict.fromkeys(packages))


def loader_specs(steps, selected):
    loaders = [spec for j,name in profiles.assignments(steps)
               for spec in placement.loaders(selected[name],j).values()]
    for step in steps:
        if step["kind"] == "videofill" and step.get("engine") == "still":
            from capabilities.videofill.plan import repaint_step

            still = repaint_step(step)
            loaders.extend(placement.loaders(profiles.metadata(profiles.model_id(still)), still).values())
    return loaders


def dependencies(steps, locks):
    """Check selected files, tools and node families without starting a server."""
    full = steps is None
    if steps and any(step["kind"] in {"photosheet", "separate3d", "complete3d"} for step in steps):
        from workbench_jobs import child_briefs

        children = [child for step in steps for brief in child_briefs(step) for child in expand(brief)["steps"]]
        steps = [*steps, *children]
    needs = resources(steps or [])
    if steps and any(step["kind"] == "refsheet" for step in steps):
        from capabilities.refsheet.plan import dependency_steps

        steps = [*steps, *(job for step in steps if step["kind"] == "refsheet" for job in dependency_steps(step))]
    models = set(NODES) if full else {n.split("/")[1] for n in needs if n.startswith("comfy/")}
    if not full:
        for j in steps:
            if isinstance(j, registry.CPUFill):
                continue
            if j["kind"] != "looklock" and (j.get("loras") or j.get("lora")):
                models.add("lora")
            for guide in profiles.controls(j):
                models.add("pose")
                if profiles.controlnet(guide)["family"] == "xinsir-union":
                    models.add("xinsir-union")
            for ref in profiles.ip_references(j):
                models.add("reference")
                if ref.get("reference_fit") == "pad":
                    models.add("reference_pad")
            for region in j.get("regions", []):
                models.add("regions" if "box" in region else "region_masks")
            if j["kind"] in profiles.DRAW and j.get("tileable"):
                models.add("texture")
                if j.get("engine", profiles.default_engine(j)) in ("klein", "zimage"):
                    models.add("texture_attention")
    qwen = full or any(n.startswith("qwen-") for n in needs)
    kokoro = full or "kokoro" in needs
    kinds = {s["kind"] for s in steps or []}
    commands = []
    if kokoro:
        commands.append("espeak-ng")
    video_input = any(j["kind"] == "vid2sheet" and Path(j["input"]).suffix.lower() in vid2sheet.VIDEO_FORMATS
                for j in steps or [])
    if qwen or kokoro or {"music","sfx","acestep","wan"} & models or video_input or {"wavcheck", "audiopack", "sfxvar"} & kinds:
        commands.append("ffmpeg")
    if {"audioqa", "audiopack", "video"} & kinds or any(
            depth_map.raw(s) or
            (s["kind"] == "wavcheck" and wavcheck.needs_probe(s)) for s in steps or []):
        commands.extend(["ffprobe"] if "ffmpeg" in commands else ["ffprobe", "ffmpeg"])
    if any("ktx2" in j for j in steps or []):
        commands.append("ktx")
    if any("glbpack" in j for j in steps or []):
        commands.append("gltfpack")
    nodes = {node for k in models for node in NODES.get(k, "").split()}
    if models & {"klein", "qwenedit"} and (full or any(
            j["kind"] == "edit" or j.get("references") for j in steps)):
        # A future input may need either reference encoder, depending on its size.
        nodes.update(("ImageScale", "ImageScaleToTotalPixels", "VAEEncode"))
    loaders = []
    if full:
        files=locks
        nodes.update(node for node, _ in placement.LOADERS.values())
    else:
        selected=profiles.selected(steps)
        textured = {profiles.model_id(j) for j in steps
                    if j["kind"] == "mesh" and j.get("material") != "clay"}
        for name, profile in selected.items():
            if profile.get("family") == "mesh" and name not in textured:
                profile["files"].pop("texture_vae")
        files=profiles.weight_rows(selected, locks) + rigging.required_files(steps)
        from capabilities.mesh import run as mesh_runner
        if any(mesh_runner.selected(job) for job in steps):
            commands.append(str(mesh_runner.python_path()))
        import remove_shared
        for j in steps:
            if j["kind"] == "edit" and (drawn := remove_shared.models(j)):
                files.extend(remove_shared.removal_drafts.weights(drawn, locks))
        if "mvadapter" in needs:
            files.extend(multiview.weights())
        for j in steps:
            if isinstance(j, registry.CPUFill):
                continue
            for item in contract.looklock.adapters(j) if j.get("lora") or j.get("loras") else ():
                if contract.looklock.supplied(item):
                    continue  # A step output, staged for ComfyUI when the step runs.
                rec = contract.looklock.fetched_lora(item["file"])
                slot_file = rec["slot_file"] if rec else item["file"]
                path = "comfyui/models/loras/" + slot_file
                if not rec and "/" in slot_file:
                    import model_fetch
                    rec = next(
                        (r for r in model_fetch.fetched_records(profiles.runtime_home).values()
                         if r.get("slot_file") == slot_file),
                        None,
                    )
                if rec:
                    row = {"path": path, "group": "lora", "install_id": rec["id"],
                           "source": rec.get("source_url"),
                           "license": (rec.get("license") or {}).get("name", "unknown")}
                    # Older fetched records can describe a local LoRA without an install pin.
                    if rec.get("sha256") and rec.get("bytes"):
                        row.update(sha256=rec["sha256"], bytes=rec["bytes"])
                    files.append(row)
                else:
                    files.append(next((r for r in locks if r["path"] == path),
                                      {"path": path, "group": "lora", "source": "local"}))
            if (j["kind"] in profiles.REPAIR or j["kind"] == "repaint") and (
                j.get("engine") == "zimage" or profiles.model_id(j) == "zimage"
            ):
                import repaint
                path = "comfyui/models/model_patches/" + repaint.ZIMAGE_PATCH
                files.append(next((r for r in locks if r["path"] == path),
                                  {"path": path, "group": "zimage-control", "source": "local"}))
                nodes.update(("ModelPatchLoader", "ZImageFunControlnet"))
            if j["kind"] == "video" and profiles.fixed_video_engine(j):
                files.extend(video.weights(j, locks))
                nodes.update(video.extra_nodes(j))
            if j["kind"] in ("music", "audio") and profiles.fixed_audio_engine(j):
                files.extend(acestep.weights(j, locks))
                nodes.update(acestep.extra_nodes(j))
            if j["kind"] in registry.PLUGINS:
                weights = registry.hook(j["kind"], "weights")
                if weights:
                    files.extend(weights(registry.normalize(j), locks))
                elif j["kind"] not in profiles.FAMILIES:
                    for name in registry.PLUGINS[j["kind"]]["models"]:
                        if name in profiles.BASE:
                            files.extend(profiles.weight_rows({name: profiles.metadata(name)}, locks))
                        else:
                            rows = [row for row in locks if row["group"] == name]
                            if not rows:
                                raise ValueError(f"Unknown model ID {name}")
                            files.extend(rows)
        # Replace native loaders per slot, retaining both in mixed jobs.
        nodes.difference_update(node for node, _ in placement.LOADERS.values())
        loaders = loader_specs(steps,selected)
        nodes.update(node for node, _ in loaders)
        for row in locks:
            group = row["group"]
            if group == "reference" and group in models:
                files.append(row)
    if full or any(j["kind"] == "interpolate" for j in steps):
        from model_records import recipe
        files = [*files, *(dict(row, group="rife", source=row["url"]) for row in recipe("rife")["files"])]
        commands.append(str(interpolate.python_path()))
    from model_records import lock_rows
    checks = [j for j in steps or [] if j["kind"] == "audioqa"]
    if any("text" in j or j.get("transcribe") for j in checks):
        files = [*files, *lock_rows("tools/artpipe/capabilities/transcriptalign/audioqa.lock.json")]
    if any("prompt" in j for j in checks):
        files = [*files, *lock_rows("workflows/artpipe/audioqa.lock.json")]
    import block_needs
    wanted = {group for j in steps or [] for group in block_needs.groups(j)}
    single = {path for j in steps or [] for path in block_needs.paths(j)}
    files = [*files, *(row for row in locks if row["group"] in wanted or row["path"] in single)]
    for j in steps or []:
        commands.extend(block_needs.commands(j))
    # Preserve native loaders required by separate video, audio and scene graphs.
    for family in models - profiles.PRECISION.keys():
        nodes.update(NODES.get(family, "").split())
    for j in steps or []:
        if j["kind"] in ("music", "audio") and acestep.is_ace(j):
            nodes.update(acestep.extra_nodes(j))
    if any(depth_map.raw(j) for j in steps or []):
        nodes.add(depth_map.RAW)
    if any(j["kind"] == "diorama" for j in steps or []):
        nodes.update(node for k in models for node in NODES.get(k, "").split())
    requirements = plugin_needs(steps)
    if "cutout" in models:
        requirements.append(registry.PLUGINS["cutout"]["needs"])
    for req in requirements:
        nodes.update(req.get("nodes", []))
        commands.extend(req.get("commands", []))
    if full or any(j["kind"] == "video" and "input" in j for j in steps):
        nodes.update(("LoadImage", "ImageFromBatch"))
    if any(j.get("multiview") for j in steps or []):
        nodes.update(("BatchImagesNode", "ImageGrid"))
    return {"files":list({r["path"]: r for r in files}.values()), "packages":runtime_packages(steps),
            "commands":list(dict.fromkeys(commands)), "nodes":nodes,
            "loaders":loaders, "server_flags":placement.requirements(steps or []),
            "server_packages":["gguf"] if nodes.intersection(placement.GGUF_NODES.values()) else [],
            "blender": full or "blender" in needs or any(r.get("blender") for r in requirements),
            "qwen":qwen, "ace_edit":full or "acestep-edit" in needs}
