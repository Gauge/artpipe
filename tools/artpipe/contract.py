"""Check job structure and file headers during planning, then inspect media before execution."""

import math
import re
import struct
import zlib
from importlib import import_module
from pathlib import Path

import artifacts
import atlaspack
import caller_files
import litsprite
import impostor
import animqa
import acestep
import looklock
import choice
import model_profiles as profiles
from model_records import graph_defaults
import pixel_edits
import edit_recipe
import pose_edits
import hand_repair
import depth_map
import diorama
import handoffs
import tile3d
import rigging
import registry
import soft_matte
import shapes
import seam_option
import qacheck
import repaint
import repair_families
import multiview
import vid2sheet
import dirsprite
import interpolate
import video
from capabilities.voice.plan import VOICES, SPEAKERS, LANGUAGES
import sprites
import vfx3d

EXTENSIONS = ("normalmap", "glbcheck", "flipbook", "subtitles", "wavcheck", "pixelize", "autotile", "dircheck", "qacheck", "litsprite", "shadowproxy", "voxstack", "animexport", "animqa", "audiopack", "audioloop", "sfxvar", "uisound", "audioqa", "looklock")

DRAW = profiles.DRAW
BATCHED = DRAW + profiles.REPAIR + ["edit", "pose", *profiles.AUDIO, "mesh"]
REPAIR_MODE_FIELDS = {
    "inpaint": {"mask", "method", "added_words", "grow", "inpaint_latent", "tile_size", "target", "overlap", "context", "protect", "grain_patches", "work_pixels",
                "crop_context", "feather", "ramp", "keep_backdrop", "match_edge", "max_leak", "check_paste",
                "control", "controlnet", "control_type", "control_strength", "hand_repair"},
    "outpaint": {"pad", "method", "added_words", "grow", "overlap", "feather", "prefill", "work_pixels", "seam_cut", "two_pass"},
    "img2img": {"tile_size", "target", "overlap", "context", "input_tint", "mask", "protect", "recolor", "work_pixels", "crop_context", "feather", "ramp",
                "keep_backdrop", "match_edge", "max_leak", "check_paste", "control", "controlnet", "control_type",
                "control_strength", "hand_repair"},
}
ALL_REPAIR_MODE_FIELDS = frozenset().union(*REPAIR_MODE_FIELDS.values())
WORK_PIXELS_HELP = ("Sampling area. Smaller canvases are upscaled to about this many pixels, sampled and "
                    "resized back. Larger canvases keep their size. 0 samples at canvas size.")
METHOD_HELP = {"with a mask": repaint.METHODS, "engine": "paint runs on the model that made the picture, or on the engine you name; the others on klein",
               "tested": "the methods on klein are preliminary"}
BASE = "prompt engine steps lora lora_weight lora_clip_weight"
SAMPLE = " negative sampler scheduler cfg guidance clip_skip prediction zsnr shift vae checkpoint use_tuned_profile"
IMAGE = BASE + " width height cutout cutout_engine clean_haze restore_drawn plain_background input references"
SHEET = " fps padding columns pivot durations_ms loop preview texturepacker ktx2 image_formats"
PROJECTION_LIMITS = ("max_fallback_fraction", "max_negative_z_fraction", "max_zero_ao_fraction", "max_miss_fraction")
MESHPREP_DEFAULTS = {"max_triangles": 4000, "height": 1.0, "texture_size": 1024, "samples": 4,
                     **dict.fromkeys(PROJECTION_LIMITS)}
REFERENCE_STAGES = ("initial", "refine", "both")
REFERENCE_FITS = ("center", "pad")
REFERENCE_ROLES = ("subject", "appearance")
FIELDS = {
    **rigging.FIELDS,
    **{k: IMAGE + SAMPLE + " size style regions optical_sizes optical_inputs ktx2 image_formats tileable pose keypoints figure_scale yaw views base recolor consistency" for k in DRAW},
    "edit": IMAGE + SAMPLE + " size added_words mask protect element new_element draft_mask draft_choice box points negative_points box_mode box_choice outline_only outlines_from pixel_art seam own_model operation spatial_hints recolor pose keypoints figure_scale yaw regions crop_context feather ramp keep_backdrop match_edge reference_crops max_leak check_paste transform fill seam_width repose canvas cleanup hand_repair distill denoise work_pixels keep_source keep_unchanged prompt_recipe behind body_side remove_target remove_belongs stays neighbours goes_too rejoin pick redraw show_target edit_model drafts",
    "pose": "prompt added_words style steps lora lora_weight lora_clip_weight width height size cutout cutout_engine clean_haze restore_drawn control keypoints figure_scale yaw strength pose reference weight denoise"
    + " controlnet control_type reference_stage reference_fit role regions views base recolor consistency" + SAMPLE,
    "repair": BASE + SAMPLE + " mode method added_words input denoise mask inpaint_latent protect recolor input_tint grow pad feather ramp keep_backdrop match_edge prefill tile_size target overlap context grain_patches work_pixels crop_context max_leak check_paste control controlnet control_type control_strength hand_repair seam_cut two_pass",
    "img2img": BASE + SAMPLE + " mode input denoise input_tint mask protect tile_size target overlap context recolor work_pixels crop_context feather ramp keep_backdrop match_edge max_leak check_paste control controlnet control_type control_strength hand_repair",
    "inpaint": BASE + SAMPLE + " mode method added_words input denoise mask inpaint_latent grow tile_size target overlap context protect grain_patches work_pixels crop_context feather ramp keep_backdrop match_edge max_leak check_paste control controlnet control_type control_strength hand_repair",
    "outpaint": BASE + SAMPLE + " mode method added_words input denoise pad grow overlap feather prefill work_pixels seam_cut two_pass",
    "depth": "input engine bits distance resolution sky_clip mask",
    "upscale": "input scale method anchor style tile_size target overlap context protect",
    "tile": "input size field redraw edit_engine steps sampler scheduler cfg prompt model ktx2 image_formats",
    "particles": "size count effect preset color palette intensity radius amount" + SHEET,
    "vfx3d": "effect preset frames resolution seed color palette camera sim_resolution samples density blur glow blend motion_vectors" + SHEET,
    "animate": "size parts count pixel_exact" + SHEET,
    "layers": "input layers size indexed",
    "atlas": "input frames frame_names blend" + SHEET,
    "atlaspack": atlaspack.FIELDS,
    "vid2sheet": vid2sheet.FIELDS,
    "dirsprite": dirsprite.FIELDS,
    "video": video.FIELDS,
    "interpolate": interpolate.FIELDS,
    "mesh": "input front left back right faces material matte texture_size resolution remesh allow_open glbpack loading",
    "meshprep": "input low cage pivot uv_set uv_tile decal bake_maps " + " ".join(MESHPREP_DEFAULTS) + " glbpack",
    "impostor": "input " + " ".join(impostor.DEFAULTS),
    "parallax": "layers spacing height depths crop glbpack",
    "diorama": diorama.FIELDS,
    "tile3d": tile3d.FIELDS,
    "multiview": multiview.FIELDS,
    "audio": "prompt seconds loop trim_db trim_start ending engine " + acestep.FIELDS + " steps",
    "music": "prompt seconds loop trim_db ending engine " + acestep.FIELDS,
    "sfx": "prompt seconds loop trim_db trim_start engine mode steps",
}
REQUIRED = {
    "impostor": "input",
    **{k: "input" for k in rigging.FIELDS},
    **{k: "prompt" for k in DRAW + ["pose", "sfx"]},
    **{k: "input" for k in ["mesh", "meshprep", "upscale", "depth"]},
    "edit": "input prompt",
    "repair": "input prompt",
    "img2img": "input prompt",
    "inpaint": "input mask prompt",
    "outpaint": "input prompt",
    "parallax": "layers",
    "diorama": "input",
    "tile3d": "input tiles",
    "animate": "parts",
    "vid2sheet": vid2sheet.REQUIRED,
    "dirsprite": "input",
    "video": "prompt",
    "interpolate": interpolate.REQUIRED,
    "multiview": multiview.REQUIRED,
}
for kind in profiles.FAMILIES.keys() - registry.PLUGINS.keys():
    if kind == "multiview":
        FIELDS[kind] += " model"
        continue
    FIELDS[kind] += " model variant offload"
    if "weight_dtype" not in FIELDS[kind].split() and any(
            {"denoiser", "depth"} & profiles.BASE[f].keys() for f in profiles.FAMILIES[kind]):
        FIELDS[kind] += " weight_dtype"
for kind in looklock.CONSUMERS:
    FIELDS[kind] += " look look_hash palette loras"
    if kind == "edit" or kind in profiles.REPAIR:
        FIELDS[kind] += " style"
for kind in BATCHED:
    FIELDS[kind] += " batch_size"
DEFAULTS = {"meshprep": MESHPREP_DEFAULTS}
for kind in EXTENSIONS:
    module = import_module(kind)
    FIELDS[kind], REQUIRED[kind] = module.FIELDS, module.REQUIRED
    if hasattr(module, "DEFAULTS"):
        DEFAULTS[kind] = module.DEFAULTS
registry.check_collisions(FIELDS)
for kind, spec in registry.PLUGINS.items():
    FIELDS[kind] = " ".join(registry.fields(spec))
    REQUIRED[kind] = " ".join(registry.compact(spec)["required"])


def describe(*, deprecations=None):
    fields = {
        kind: dict(required=REQUIRED.get(kind, "").split(), fields=values.split())
        for kind, values in FIELDS.items()
    }
    for name, spec in registry.PLUGINS.items():
        if "limitations" in spec:
            fields[name]["limitations"] = spec["limitations"]
        if target := spec.get("engine_for"):
            targets = [target, "audio"] if target == "sfx" else [target]
            for dest in targets:
                schema = fields[dest]
                schema["fields"].extend(key for key in registry.fields(spec) if key not in schema["fields"])
                engine = name[len(target) + 1:]
                schema.setdefault("engines", {})[engine] = {"kind": name, **spec["engines"][engine]}
        if deprecations is None or name in deprecations:
            if deprecated := registry.hook(name, "DEPRECATED"):
                fields[name]["deprecated"] = dict(deprecated)
            if defaults := registry.hook(name, "DEFAULTS"):
                fields[name]["defaults"] = registry.copy_defaults(defaults)
    for tool, mapping in profiles.ALIASES.items():
        fields[tool]["aliases"] = {alias: dict(opts) for alias, opts in mapping.items()}
    for alias, tool in profiles.ALIAS_OF.items():
        fields[alias]["alias_for"] = {"kind": tool, **profiles.ALIASES[tool][alias]}
    for kind, defaults in DEFAULTS.items():
        fields[kind]["defaults"] = {
            k: list(v) if isinstance(v, list) else v for k, v in defaults.items()
        }
    fields["multiview"]["defaults"] = {**multiview.DEFAULTS, "model": "sdxl"}
    fields["atlaspack"]["defaults"] = atlaspack.DEFAULTS.copy()
    fields["dirsprite"].update(defaults=dirsprite.DEFAULTS, options=dirsprite.OPTIONS)
    fields["diorama"].update(limitations=diorama.LIMITATIONS, defaults=diorama.DEFAULTS.copy(), options=diorama.OPTIONS)
    fields["litsprite"].update(limitations=litsprite.LIMITATIONS, depth=litsprite.DEPTH, engine=list(litsprite.ENGINES),
                               methods=litsprite.METHODS, maps=litsprite.MAPS,
                               conventions=litsprite.normalmap.CONVENTIONS, kernels=litsprite.normalmap.KERNELS)
    for kind in EXTENSIONS:
        mod = import_module(kind)
        if hasattr(mod, "CHOICES"):
            fields[kind]["choices"] = dict(mod.CHOICES)
    fields["impostor"].update(
        defaults={k: list(v) if isinstance(v, list) else v for k, v in impostor.DEFAULTS.items()},
        modes=impostor.MODES, passes=impostor.PASSES, ranges=impostor.RANGES,
    )
    fields["vid2sheet"].update(
        choices={"alpha": list(vid2sheet.ALPHA_MODES), "anchor": ["centroid", "bottom-center", "fixed"]},
        defaults=dict(fps=24, start=0, max_frames=vid2sheet.DEFAULT_MAX_FRAMES, alpha="luma",
                      gamma=1, threshold=0.03, key="#00ff00", tolerance=0.15, anchor=vid2sheet.ANCHOR_DEFAULT,
                      padding=2, loop=False, loop_threshold=0.01, edge_radius=0, clean_haze=True, key_holes=False),
        corrections="Grayscale alpha or RGBA strokes, one per correction_frames index after extraction",
        correction_frames="zero-based, default [0] for one correction", spill="known background #rrggbb",
        applies_to={"threshold": list(vid2sheet.ADDITIVE), "gamma": ["luma"],
                    "key": ["key"], "tolerance": ["key"], "key_holes": ["key"], "clean_haze": ["matte"]},
    )
    for kind in profiles.IMAGE_KINDS:
        schema = fields[kind]
        if kind not in (*choice.KINDS, "edit"):
            schema["default_engine"] = profiles.default_engine({"kind": kind})
        if kind in DRAW:
            schema["choose_model"] = choice.RULE
            tested = {name: {"sampler": "euler", **graph_defaults(name)}
                      for name in ("klein", "zimage", "sdxl", "anime", *repair_families.PICTURES)}
            schema["defaults"] = {"cutout": False, "clean_haze": True, "tileable": False, "batch_size": 1, "seed": 42}
            schema["tested"] = {
                **{k: {name: values[k] for name, values in tested.items()} for k in ("steps", "cfg")},
                **{k: {name: values[k] for name, values in tested.items() if k in values}
                   for k in ("guidance", "sampler", "scheduler", "shift")},
                "sd15_size": list(profiles.SD15_IMAGE_SIZES[kind]),
            }
            schema["prompt_facts"] = {e: profiles.PROMPT_FACTS[e] for e in ("klein", "sdxl", "animagine", "anime", "zimage", *repair_families.PICTURES)}
        if kind in ("edit", "img2img", "repair"):
            schema["engine_if_set"] = {"recolor": "cpu"}
    fields["depth"].update(engine=list(depth_map.ENGINES), bits=list(depth_map.BITS), distance=list(depth_map.DISTANCES),
                           defaults={"engine": depth_map.DEFAULT, "bits": 8, "distance": "inverse (da2_small), plain (da3)",
                                     "sky_clip": False, "resolution": "700 (da3)", "model": "depth (da3)"},
                           engine_if_set=dict.fromkeys(depth_map.DA3_ONLY, "da3"))
    fields["upscale"]["defaults"] = {"scale": 2, "method": "auto", "anchor": True, "model": "upscale"}
    fields["pose"].update(
        controlnets=profiles.CONTROL_TYPES,
        defaults={"pose": "stand_apy", "figure_scale": 0.86,
                  "controlnet": profiles.DEFAULT_CONTROLNET, "control_type": "pose",
                  "reference_stage": "refine", "reference_fit": "center", "weight": 0.55,
                  "strength": 1.0, "denoise": 0.36, "role": "subject", "cutout": False, "clean_haze": True,
                  "batch_size": 1},
        choose_model=choice.RULE, tested={"sdxl": graph_defaults("sdxl")},
        implicit_skeleton=(
            "Synthesizes pose='stand_apy' at figure_scale=0.86 (832x1216) into control.png unless "
            "control or keypoints is set, or regions supplies a regional control without global pose/keypoints/control."
        ),
        prompt_facts={e: profiles.PROMPT_FACTS[e] for e in ("sdxl", "animagine")},
        reference_stage=REFERENCE_STAGES, reference_fit=REFERENCE_FITS, role=REFERENCE_ROLES,
    )
    import remove_shared
    fields["edit"].update(
        choose_model="Use the picture's own model where it fits. Add, replace and remove drafts and edits of the whole picture fall back to Klein. "
                     "For other selective edits, name an engine if the source model is unusable. ./art route edit lists the models.",
        defaults={"engine": f"{profiles.default_engine({'kind': 'edit'})} for an edit of the whole picture whose own model is unknown; else the model that made the picture, or named by you", "size": "input dimensions capped at 1.25 MP (multiples of 16)",
                  "figure_scale": 0.86, "cutout": False, "clean_haze": True, "batch_size": 1, "steps": graph_defaults("klein")["steps"], "keep_source": True,
                  "crop_context": edit_recipe.crop_default()},
        hand_repair=dict(hand_repair.DEFAULTS),
        prompt_recipe={"instruction": " or ".join(edit_recipe.INSTRUCTIONS),
                       "source": "the colour being replaced (recolour), or the thing to cover (material, default main object)",
                       "colour": "the colour asked for", "material": "what the surface should look like (material)",
                       "style": f"{edit_recipe.DEFAULT_STYLE} (default), then {' or '.join(edit_recipe.STYLES[1:])}",
                       "prompt": "a prompt on the step wins over the wording"},
        prompt_facts={e: profiles.PROMPT_FACTS[e] for e in ("klein", "qwenedit")},
    )
    for kind in (*DRAW, "edit", "pose"):
        fields[kind]["regions"] = {
            "mask": "grayscale image, white guides the output", "prompt": "optional local text",
            "reference": "image", "weight": "SDXL 0.55, Klein 1.0", "control": "prepared image",
            "strength": 1.0, "sdxl": {"role": list(REFERENCE_ROLES), "reference_fit": REFERENCE_FITS,
                                      "control_type": profiles.CONTROL_TYPES},
            "klein": "one reference or control per mask, relative prediction weights",
        }
        if kind in DRAW:
            fields[kind]["regions"]["anime_or_sdxl"] = {"box": ["x", "y", "width", "height"],
                                                        "prompt": "text", "strength": 1.0}
        else:
            fields[kind]["regions"].pop("klein" if kind == "pose" else "sdxl")
            fields[kind]["regions"]["weight"] = .55 if kind == "pose" else 1.0
    repair_prompts = {e: profiles.PROMPT_FACTS[e] for e in ("sdxl", "klein", "animagine", "anime", "zimage", *repair_families.PICTURES)}
    outpaint_prompts = {e: profiles.PROMPT_FACTS[e] for e in ("sdxl", "klein", "animagine", "anime", *repair_families.PICTURES)}
    img2img_prompts = {e: profiles.PROMPT_FACTS[e] for e in ("sdxl", "animagine", "anime", "zimage", *repair_families.PICTURES)}
    fields["repair"].update(
        modes=list(profiles.REPAIR_ALIASES),
        input_tint="#rrggbb midtone before encoding (mode=img2img)",
        work_pixels=WORK_PIXELS_HELP,
        defaults={
            "mode": "inpaint", "method": "paint", "engine": "the model that made the picture, else named by you",
            "denoise": dict(profiles.REPAIR_DENOISE),
            "pad": [128, 0, 128, 0], "grow": 8, "overlap": 0, "feather": 0,
            "batch_size": 1, "work_pixels": profiles.REPAIR_WORK_PIXELS,
            **{k: {name: graph_defaults(name)[k] for name in ("sdxl", "anime")} for k in ("steps", "cfg")},
            "sampler": {"sdxl": "dpmpp_2m", "anime": "euler_ancestral"},
            "scheduler": {"sdxl": "karras", "anime": "simple"},
        },
        prompt_facts=repair_prompts,
        required=["input", "mask (mode=inpaint)", "prompt (or recolor when mode=img2img)"],
        mask="white edits, black preserves", protect="white preserves, gray feathers",
        denoise="Single masked repairs and extensions use repaint defaults. Explicit denoise overrides the recipe. The defaults table lists the base repair sampler values.",
        grow="Inpaint mask growth in pixels. At denoise 0.8 and above, an explicit grow uses VAE inpaint with a blanked selection.",
        prefill="Outpaint defaults to reflect. gray starts the added area at mid-grey (denoise 1 by default).",
        hand_repair=dict(hand_repair.DEFAULTS),
        recolor=[{"name": "text", "mask": "image", "color or palette": "#rrggbb or list",
                  "preserve_luminance": False}],
    )
    fields["inpaint"].update(
        defaults={"mode": "inpaint", "method": "fill for a described new thing, else paint", "engine": "the model that made the picture, else named by you", "denoise": 0.95, "batch_size": 1,
                  "work_pixels": profiles.REPAIR_WORK_PIXELS},
        grow="Mask growth in pixels. At denoise 0.8 and above, an explicit grow uses VAE inpaint with a blanked selection.",
        denoise="Single SDXL and anime repairs use repaint strength 1 by default. Batches and tiles use 0.95.",
        work_pixels=WORK_PIXELS_HELP,
        prompt_facts=repair_prompts,
    )
    for kind in ("repair", "inpaint"):
        fields[kind].update(method=METHOD_HELP, added_words="with a method: false sends your prompt without the method's own sentences; the plan shows them")
    fields["edit"].update(added_words="with a look: false leaves out the sentence that keeps the character; the plan shows it")
    fields["pose"].update(added_words="false leaves out the words that name the pose; the plan shows them")
    fields["outpaint"].update(
        method={"paint": repaint.METHODS["paint"], "fill": repaint.METHODS["fill"], "engine": "fill runs on klein"},
        added_words="with method fill: false sends your prompt without its sentences; the plan shows them",
        defaults={"mode": "outpaint", "engine": "the model that made the picture, else named by you", "denoise": profiles.REPAIR_DENOISE["outpaint"],
                  "prefill": "reflect", "pad": [128, 0, 128, 0], "grow": 8, "overlap": 0, "feather": 0,
                  "batch_size": 1, "work_pixels": profiles.REPAIR_WORK_PIXELS},
        prefill="reflect continues nearby source pixels. gray starts the added area at mid-grey (denoise 1 by default).",
        denoise="Reflect defaults to 0.88. SDXL uses 1 when the ProMax repaint guide is installed. Explicit denoise overrides both.",
        work_pixels=WORK_PIXELS_HELP,
        prompt_facts=outpaint_prompts,
    )
    fields["img2img"].update(
        input_tint="#rrggbb midtone before encoding",
        defaults={"mode": "img2img", "engine": "the model that made the picture, else named by you", "denoise": 0.45, "batch_size": 1,
                  "work_pixels": profiles.REPAIR_WORK_PIXELS},
        work_pixels=WORK_PIXELS_HELP,
        prompt_facts=img2img_prompts,
    )
    crop_help = ("Fraction of the mask's larger side added around its bounding box; the crop is redrawn at about 1 MP "
                 "and pasted back through the mask (needs mask)")
    feather_help = "Soften the mask inward by this many pixels (never grows it)"
    for kind in ("edit", "repair", "inpaint", "img2img"):
        fields[kind].update(crop_context=crop_help, feather=feather_help if kind != "repair" else
                            "outpaint: blend width; inpaint/img2img with crop_context: " + feather_help,
                            max_leak="with crop_context: fail when unmasked crop spill exceeds this fraction (0..1)",
                            check_paste="with crop_context: fail when final-pixel paste seam/backdrop/foreign check fails (bool or limit dict)")
    for kind in ("repair", "inpaint", "img2img"):
        fields[kind].update(control_type="engine zimage: canny, depth or gray taken from the input",
                            control_strength="engine zimage: 0..2, default 1",
                            cfg="positive guidance scale; engine zimage refuses cfg other than 1",
                            negative="negative prompt; engine zimage refuses negative")
    fields["edit"].update(
        transform=[{"name": "text", "mask": "image (element in input)", "from": "image (optional other image)",
                    "from_mask": "image", "box": "[x0,y0,x1,y1] or scale/offset/anchor", "mirror": False,
                    "rotate": 0, "blend": "alpha or poisson"}],
        keep_source="true (default): the result has the input's size and alpha; false returns the engine's canvas as is",
        keep_unchanged="true: generate an edit and paste the detected change through mask.png. Pixels outside that mask and source alpha stay exact.",
        prompt="what to draw. With operation=remove it is your whole sentence: it replaces the built one, is sent to the letter and is drawn on the unmarked picture. "
               "Leave it out there and the sentence is built from element, remove_belongs, stays, goes_too and behind",
        behind="required for whole-picture removal, also beside a prompt: one full sentence describing what is seen there after removing the named thing and its cast shadow. "
               "It goes into the built sentence and the hole drafts, never into your own prompt, and stays with the saved drafts",
        edit_model="with operation=add, replace or remove: the model of the drafts, " + ", ".join(m for m in remove_shared.supported_edit_models() if m != "klein")
                   + ". Uses a compatible source model or klein-4b when omitted. Name flux3-klein explicitly and give it your own long prompt",
        drafts="with operation=add, replace or remove: [{edit_model?, prompt?, seeds?}]. Without seeds, each ask draws seed and seed + 1. Remove can build the sentence; add and replace need your prompt.",
        remove_target="source-size mask with white marking the thing: then write its name in element. Or a saved outline number such as #1 with outlines_from: "
                      "element is needed only where that outline has no name of its own",
        remove_belongs="names of what goes with the removed thing: held tools, parts, cast shadow or reflection. Each is a goes_too entry: its one outline goes, of several the one that touches the thing, never one in stays. Also with outlines_from and rejoin",
        show_target="on a fresh removal, both (default), words, or hole",
        body_side="true on a fresh removal whose input is a draft of an earlier one: SAM 3 measures beside each draft how much wider or narrower the body came back than the first picture shows it (body +31/-13 px)",
        stays="optional list of names, box search hints, mask paths, or {name, say, mask|box|element|number} of things touching/near the edit that stay exact from source (supported on remove, replace, add, and rejoin)",
        neighbours="alias of stays: things that stay exact from source even where the draft changed them (supported on remove, replace, add, and rejoin)",
        goes_too="optional mask path, [x0,y0,x1,y1] box search hint, element name, {name, say, mask|box|element|number}, or list of parts/effects that go with the edit however far they reach (supported on remove, replace, add, and rejoin); a box_mode='box' dict with no say/name works on the join only without entering the prompt",
        rejoin="optional path or @STEP/changes.json (add/replace) or @STEP/removal.json (remove) of a prior step whose saved drafts are rejoined on CPU with new stays/neighbours or goes_too, also numbers of its sheet such as P1. Without these the join uses the mask of the drafts",
        pick="with rejoin: candidate ID (such as whole_1) or 1-based sheet number; accepts a saved join without a new drawing",
        redraw="with rejoin of a removal: \"failed\" draws again only the asks whose model failed there, with their own model, sentence and seed",
        draft_mask="optional source-size white-on-black outline of the new thing in a saved raw draft, for CPU rejoin",
        draft_choice="with rejoin: 1-based number, list of numbers (e.g. [1, 2]), or 'all' picking among numbered new-thing instances shown on sheet.png",
        outlines_from="optional path or @STEP/removal.json (remove) or @STEP/changes.json (replace/add) of an earlier outline step whose numbered outlines (#1, #2, ...) are reused without a second SAM 3 search",
        element="with edit + keep_unchanged: name of the thing to mark via SAM 3 (alone or with box to steer the outline). With both or all the before it, such as both sleeves, every one that is found is meant",
        new_element="with edit + keep_unchanged (replace/add): name of the new or added thing to outline on the raw draft via SAM 3",
        box="with edit + keep_unchanged: pixel rectangle [x0, y0, x1, y1]; SAM 3 finds the outline of the thing inside it (add element or points to steer, or box_mode='rectangle' to use the raw rectangle)",
        points="positive pixel point [x, y] or list [[x, y], ...]; steers a source box search or the draft outline on rejoin of add or replace",
        negative_points="negative pixel point [x, y] or list [[x, y], ...] for a source box search or the draft outline on rejoin",
        box_mode="with edit + keep_unchanged + box: 'outline' (default: find the thing in the box via SAM 3) or 'rectangle' (take the raw rectangle)",
        box_choice="1-based number selecting one thing inside box with keep_unchanged; box is required even with outlines_from",
        outline_only="with edit + keep_unchanged: true returns the found outline picture alone before paying for any draft",
        pixel_art="with edit + keep_unchanged: optional true or false overriding grid-based pixel-art detection in the join",
        seam="with edit + keep_unchanged: measured-band min-cut seam ('auto', 'off', pixel width, [x0,y0,x1,y1] box, mask path, or {band})",
        own_model="with edit + keep_unchanged (replace/add): optional SDXL/Flux profile or .safetensors checkpoint for a light pass (false disables)",
        operation="with edit + keep_unchanged: add | replace | remove | edit (required so Artpipe never guesses from prompt words; remove sets keep_unchanged by itself)",
        spatial_hints="with edit + keep_unchanged: optional list of top | bottom | left | right | center to pick among multiple instances",
        crop_context=crop_help + "; the value, the steps that take it and the null that turns the crop off are "
                                 "under defaults.crop_context",
        fill="telea or none for vacated pixels", seam_width="seam.png band width in pixels, default 6",
        keep_backdrop="with crop_context: undo the redraw's shift of a flat backdrop inside the mask, up to this many levels",
        match_edge="with crop_context: shift the redrawn element's colour to continue the element it joins, measured in a ring this many pixels wide",
        ramp="with crop_context: blend the redraw in linearly from 0 at the mask edge to 1 this many pixels inside",
        reference_crops="with crop_context and references: 'same', 'full' or per-reference list of 'same'/'full'/[x0,y0,x1,y1]/{box|mask|element, scale, mirror}; element names the thing to find in the reference",
        repose={"from": "image (a pose edit of the input, same canvas)", "keypoints": "18 COCO-18 [x,y,c] target, canvas fractions",
                "source_keypoints": "18 COCO-18 [x,y,c] of the input (c=0 when not found)", "limb_width": 0.067,
                "hand_length": 0.12, "hand_radius": 0.062, "junction": 0.035, "mirror": "l or r (optional)", "align": False,
                "outputs": "edited.png plus masks hole, junction, hands, hand_l, hand_r, arms, arm_l, arm_r"},
        canvas={"box": "[x0,y0,x1,y1], may extend past the edges to pad", "mask": "image (or crop to its box)",
                "context": 0, "square": False, "size": "[w,h] (default box size)", "fill": "border or #rrggbb"},
        cleanup={"flatten": "levels (near-backdrop pixels in flat areas become the backdrop)",
                 "review": "qacheck reference for conditional finishing cleanup",
                 "islands": "largest detached speck in pixels", "alpha_islands": "bool, remove specks from alpha",
                 "backdrop": "border or #rrggbb", "mask": "image (optional region)"})
    for kind in ("edit", "img2img"):
        req = (["input", "prompt (operation=remove needs behind and element, box or remove_target instead, sets keep_unchanged, and prompt is your own sentence there; prompt_recipe, recolor and transform need none)"]
               if kind == "edit" else ["input", "prompt or recolor"])
        fields[kind].update(required=req,
                            mask="white edits, black preserves", protect="white preserves, gray feathers",
                            recolor=[{"name": "text", "mask": "image", "color or palette": "#rrggbb or list",
                                      "preserve_luminance": False, "match": "{image, mask} instead of a colour",
                                      "shift": "[dL, da, db] CIELAB offset instead of a colour; keeps shading"}])
    fields["tile3d"].update(defaults=tile3d.DEFAULTS.copy(), choices=tile3d.CHOICES,
                            tiles={"tile": "index", "role": tile3d.ROLES, "direction": tile3d.DIRECTIONS,
                                  "floor": "optional index for wall, ramp or edge"})
    fields["animexport"]["options"] = import_module("animexport").DETAILS
    fields["glbcheck"]["options"] = {
        "compare": "Reimport a USD, USDZ, ABC, FBX, VRM or STL against input",
        "stl_scale": "Expected uniform factor before conversion from metres to mm (default 1)",
    }
    fields["video"].update(defaults={**video.DEFAULTS, "model":"wan", "seed":42, "work_pixels": video.WORK_PIXELS},
                           multiples={"width":32, "height":32}, frames="4n+1 in 5..16381",
                           weight_dtype=list(video.DTYPES), engine=list(video.ENGINES),
                           prompt_facts={e: profiles.PROMPT_FACTS[e] for e in video.ENGINES})
    for k in rigging.FIELDS:
        fields[k].update(defaults=rigging.DEFAULTS[k].copy(), options=rigging.OPTIONS[k].copy())
    loop = import_module("audioloop")
    fields["audioloop"].update(defaults=loop.DEFAULTS.copy(), modes=list(loop.MODES))
    score_defaults = {"beats_per_bar": 4,
                      "tempo_suffix": ". Steady {bpm} BPM, {meter} beats per bar, seamless {bars}-bar loop."}
    fields["audio"].update(
        default_engine="stable_audio",
        engines={**fields["audio"].get("engines", {}), **acestep.ENGINE_CHOICES},
        modes=["sfx", "music", *acestep.MODES],
        defaults={"mode": "sfx", "engine": "stable_audio", "music_engine": "acestep_base",
                  "seconds": {"sfx": 3, "music": 24, "acestep": 24, "moss": 3},
                  "loop": False, "batch_size": 1, "seed": 42},
        stable_audio={"required": ["prompt"],
                      "modes": {"sfx": {"model": "sfx", "seconds": 3}, "music": {"model": "music", "seconds": 24}}},
        acestep=acestep.describe(),
        goal_defaults={"score": score_defaults},
        prompt_facts={e: profiles.PROMPT_FACTS[e] for e in ("acestep_base", "acestep_xl", "acestep", "stable_audio", "moss")},
    )
    fields["music"].update(
        default_engine="acestep_base",
        engines=acestep.ENGINE_CHOICES,
        defaults={"mode": "music", "engine": "acestep_base", "seconds": 24,
                  "loop": False, "ending": "auto", "batch_size": 1, "seed": 42},
        ending={"auto": "the piece ends by itself at the asked length", "cut": "stop at the asked length, for a bed that is cut or looped later"},
        stable_audio={"required": ["prompt"]},
        acestep=acestep.describe(),
        goal_defaults={"score": score_defaults},
        prompt_facts={e: profiles.PROMPT_FACTS[e] for e in ("acestep_base", "acestep_xl", "acestep", "stable_audio")},
    )
    fields["sfx"].update(
        default_engine="stable_audio",
        defaults={"mode": "sfx", "engine": "stable_audio", "seconds": 3,
                  "loop": False, "trim_start": False, "batch_size": 1, "seed": 42},
        prompt_facts={e: profiles.PROMPT_FACTS[e] for e in ("stable_audio", "moss")},
    )
    for kind in ("sfxvar", "uisound", "audioqa"):
        fields[kind]["defaults"] = {
            k: list(v) if isinstance(v, list) else v
            for k, v in import_module(kind).DEFAULTS.items()
        }
    fields["mesh"].update(required=["input or front"],
                          help={"front": "Replace input with front and one or more of left, back, right for Pixal3D. In left the figure looks left.",
                                "faces": "At resolution 1024 the default is 64000 faces and solid repair uses 512 cells.",
                                "loading": "Choose lean with model=pixal3d for a PBR mesh from one transparent cutout "
                                           "on Linux with CUDA. For multiple views use comfy with model=pixal3d."},
                          defaults=dict(faces=16000, material="pbr", matte="auto", texture_size=1024,
                                        resolution=512, remesh=False, allow_open=False, model="mesh", batch_size=1, loading="comfy"),
                          choices=dict(material=["pbr", "clay", "vertex"], matte=["auto", "alpha", "birefnet"],
                                       resolution=[512, 1024], texture_size=[1024, 2048], loading=["comfy", "lean"]))
    fields["particles"].update(
        choices={"effect": list(sprites.PARTICLE_EFFECTS)},
        defaults={k: list(v) if isinstance(v, list) else v for k, v in sprites.PARTICLE_DEFAULTS.items()},
        deprecated={"preset": "Use effect instead."},
        facts=sprites.PARTICLE_FACTS,
    )
    fields["vfx3d"].update(
        choices={"effect": list(vfx3d.EFFECTS), "camera": ["front", "top"], "blend": list(vfx3d.BLENDS)},
        defaults={k: list(v) if isinstance(v, list) else v for k, v in vfx3d.DEFAULTS.items()},
        deprecated={"preset": "Use effect instead."},
        applies_to=vfx3d.APPLIES_TO,
        facts=vfx3d.FACTS,
    )
    fields["autotile"]["choices"] = {"corner_rule": list(import_module("autotile").CORNER_RULES)}
    fields["uisound"]["choices"] = {"style": list(import_module("uisound").STYLES)}
    fields["looklock"].update(looklock.DESCRIPTION)
    fields["qacheck"].update(qacheck.describe())
    return fields


def klein_step_notes(steps):
    """Warn about observed grids in very short, unadapted Klein base runs."""
    return [
        f"{step['id']}: {step.get('model') or 'Klein base'} at {step['steps']} steps may leave a 4 px "
        "screen-door grid. For undistilled Klein without a step-saving LoRA, use 20 to 28 steps."
        for step in steps
        if step["kind"] not in registry.PLUGINS
        and (step.get("engine") == "klein"
             or (step["kind"] == "edit" and str(step.get("model") or "").startswith("klein")))
        and type(step.get("steps")) is int and step["steps"] < 12
        and not step.get("loras") and not step.get("distill") and not profiles.is_distilled(step)
    ]


# Edits that keep nothing by themselves, or keep it through a mask.
NOT_WHOLE = frozenset("mask cutout tileable recolor transform repose canvas cleanup hand_repair".split())


def filled(doc):
    """The job with `keep_unchanged` set where its operation asks for it: taking a thing out always keeps the rest."""
    if not isinstance(doc, dict) or not isinstance(doc.get("steps"), list):
        return doc
    whole = lambda s: (isinstance(s, dict) and s.get("kind") == "edit" and s.get("operation") == "remove"  # noqa: E731
                       and "keep_unchanged" not in s and not NOT_WHOLE & s.keys())
    return {**doc, "steps": [{**s, "keep_unchanged": True} if whole(s) else s for s in doc["steps"]]} if any(map(whole, doc["steps"])) else doc


def step(j, used, local, slots=None, *, inspect_media=False):
    name = j["id"]
    k = j["kind"]
    if "tries" in j:
        import picture_gate
        picture_gate.without_tries(j)
    extras = set(j) - set(FIELDS[k].split()) - {"id", "seed", "kind"}
    if extras:
        command = f"./art describe {k}"
        recipe_fields = {
            "symbolic": "Use bpm, instruments and sections to change the composition.",
            "webimage": "Set the picture prompt on the step that generates it; webimage takes input and export formats.",
            "audiopack": "Set music on the generating step; audiopack takes input and export formats.",
            "retarget": "Use library for a saved motion, or motion for a motion file.",
            "subtitles": "Subtitles takes input cues and format.",
            "lipsync": "Lipsync takes input speech, face and optional cues.",
        }
        remedy = recipe_fields.get(k, "")
        if k in DRAW and "reference" in extras:
            remedy = "Use references (a list of paths, engine klein) instead of reference."
        if k == "layerorder" and "front_answers" in extras:
            remedy = "The answers of a front group are now in places, where drop leaves a place on the ground (before: stays) and a member's name gives it to that member."
        error = ValueError(f"{name}: unsupported keys {sorted(extras)}. "
                           f"{remedy + ' ' if remedy else ''}See {command} for accepted fields.")
        error.fix_cmd = command
        error.valid = sorted({*FIELDS[k].split(), "id", "seed"})
        raise error
    if k == "mesh":
        import mesh_views
        from capabilities.mesh import run as mesh_runner
        views = mesh_views.pictures(j)
        mesh_runner.validate(j)
        if views and ("front" not in views or "input" in j):
            raise ValueError("mesh needs front with named views. Use input only for a single picture.")
        if len(views) > 1 and (j.get("variant", "pixal3d") != "pixal3d" or j.get("model", "mesh") not in ("mesh", "pixal3d")):
            raise ValueError("Multiple mesh views require Pixal3D")
        if not mesh_runner.selected(j) and len(views) <= 1 and (j.get("model") == "pixal3d" or j.get("variant") == "pixal3d"):
            raise ValueError("Pixal3D needs front and one or more of left, back and right")
        if len(views) > 1 and j.get("matte") == "birefnet":
            raise ValueError("Use cutout first for multiple mesh views.")
    if k == "edit" and j.get("operation") == "remove" and not j.get("keep_unchanged") and not j.get("prompt"):
        raise ValueError(f"{name}: operation=remove works with keep_unchanged: true and without mask or CPU edit options. Leave "
                         "keep_unchanged out or set it, and say in behind what is seen there. prompt may stay out then.")
    for key in REQUIRED.get(k, "").split():
        if k == "mesh" and key == "input" and "front" in j:
            continue
        if key == "prompt" and k == "edit" and ("transform" in j or pose_edits.which(j) or "prompt_recipe" in j or "rejoin" in j or j.get("outline_only")
                                                or (j.get("keep_unchanged") and (j.get("operation") == "remove" or j.get("drafts")))):
            continue  # the recipe or removal writes the prompt from its own fields, rejoin and outline_only need none
        if key == "prompt" and k == "repaint" and j.get("outline_only"):
            continue  # it only searches
        if key == "prompt" and "recolor" in j and (k == "edit" or (k in profiles.REPAIR and profiles.repair_mode(j) == "img2img")):
            continue
        if key == "prompt" and k in (*DRAW, "pose") and ("views" in j or "recolor" in j):
            continue
        if key == "input" and k == "multiview" and "base" in j and "recolor" in j:
            continue
        if key == "input" and str(j.get("look", "")).startswith("$"):
            continue
        if key not in j or (not j[key] and k not in registry.PLUGINS):
            raise ValueError(f"{name}: missing {key}")
    if k == "repair" and profiles.repair_mode(j) == "inpaint" and not j.get("mask"):
        raise ValueError(f"{name}: missing mask (white where to redraw). Without one use goal repaint with "
                         "element (a name such as \"hat\") or box [x0, y0, x1, y1]")
    if k in ("layers", "atlas", "atlaspack"):
        key = "layers" if k == "layers" else "frames"
        if bool(j.get("input")) == bool(j.get(key)):
            raise ValueError(f"{name}: use input or {key} exclusively")
    if k in DRAW and (j.get("input") or j.get("references")) and j.get("engine") != "klein":
        raise ValueError(f"{name}: inputs require engine klein")
    if k == "edit" and "keep_source" in j and type(j["keep_source"]) is not bool:
        raise ValueError(f"{name}: keep_source is true or false")
    if k == "edit" and "keep_unchanged" in j:
        if type(j["keep_unchanged"]) is not bool:
            raise ValueError(f"{name}: keep_unchanged is true or false")
        if j["keep_unchanged"] and (j.get("mask") or j.get("cutout") or j.get("tileable")
                                   or ({"recolor", "transform", "repose", "canvas", "cleanup", "hand_repair"} & j.keys())):
            raise ValueError(f"{name}: keep_unchanged needs a whole-picture edit without mask, cutout, tiling or CPU edit options")
    if k == "edit" and ("element" in j or "box" in j or "points" in j or "negative_points" in j or "box_mode" in j or "box_choice" in j or "outline_only" in j or "outlines_from" in j):
        if not j.get("keep_unchanged"):
            raise ValueError(f"{name}: element, box, points, box_mode, box_choice, outline_only and outlines_from on edit require keep_unchanged: true (or use goal repaint)")
        if "outlines_from" in j and (not isinstance(j["outlines_from"], str) or not j["outlines_from"].strip()):
            raise ValueError(f"{name}: outlines_from must be a non-empty path to an outline folder or removal.json")
        if "element" in j:
            el_val = j["element"]
            if type(el_val) is int:
                if el_val < 1 or not (j.get("outlines_from") or j.get("rejoin")):
                    raise ValueError(f"{name}: numeric element requires a positive outline number with outlines_from or rejoin")
            elif not isinstance(el_val, str) or not el_val.strip():
                raise ValueError(f"{name}: element must be a non-empty string")
        if "box" in j:
            b = j["box"]
            if not isinstance(b, list) or len(b) != 4 or not all(type(v) is int for v in b) or b[0] < 0 or b[1] < 0 or b[2] <= b[0] or b[3] <= b[1]:
                raise ValueError(f"{name}: box must be [x0, y0, x1, y1] integers with x1 > x0 and y1 > y0")
        for pk in ("points", "negative_points"):
            if pk in j:
                pv = j[pk]
                is_pt = lambda p: isinstance(p, list) and len(p) == 2 and all(number(v) and v >= 0 for v in p)
                if not (is_pt(pv) or (isinstance(pv, list) and pv and all(is_pt(p) for p in pv))):
                    raise ValueError(f"{name}: {pk} must be [x, y] or a non-empty list of [x, y] pixel coordinates")
        if "box_mode" in j and j["box_mode"] not in ("outline", "rectangle"):
            raise ValueError(f"{name}: box_mode must be 'outline' or 'rectangle'")
        if "box_choice" in j and (type(j["box_choice"]) is not int or j["box_choice"] < 1 or "box" not in j):
            raise ValueError(f"{name}: box_choice must be a positive integer (>= 1) paired with box")
        if "outline_only" in j and type(j["outline_only"]) is not bool:
            raise ValueError(f"{name}: outline_only is true or false")
    if k == "edit" and "pixel_art" in j and type(j["pixel_art"]) is not bool:
        raise ValueError(f"{name}: pixel_art is true or false")
    if k == "edit" and "seam" in j:
        if not j.get("keep_unchanged") or j.get("operation") == "remove":
            raise ValueError(f"{name}: seam goes with keep_unchanged: true and operation add, replace or edit")
        try:
            seam_option.check(j["seam"])
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    if k == "edit" and "new_element" in j:
        if not j.get("keep_unchanged") or not isinstance(j["new_element"], str) or not j["new_element"].strip():
            raise ValueError(f"{name}: new_element must be a non-empty string with keep_unchanged: true")
    if k == "edit" and "draft_mask" in j:
        if (not j.get("keep_unchanged") or not j.get("rejoin") or j.get("operation") == "remove"
                or not isinstance(j["draft_mask"], str) or not j["draft_mask"].strip()):
            raise ValueError(f"{name}: draft_mask is a mask path for rejoining a saved add or replace draft")
    if k == "edit" and "draft_choice" in j:
        from whole_edit import parse_draft_choice

        if not j.get("keep_unchanged") or not j.get("rejoin") or j.get("operation") == "remove":
            raise ValueError(f"{name}: draft_choice selects numbered instances when rejoining a saved add or replace draft")
        if j.get("draft_mask"):
            raise ValueError(f"{name}: use either draft_choice or draft_mask")
        parse_draft_choice(j["draft_choice"])
    if k == "edit" and "own_model" in j:
        om = j["own_model"]
        if not j.get("keep_unchanged") or not (om is False or (isinstance(om, str) and om.strip())):
            raise ValueError(f"{name}: own_model must be false or a non-empty model/profile name with keep_unchanged: true")
    if k == "edit" and "operation" in j:
        if not j.get("keep_unchanged") or j["operation"] not in ("add", "replace", "remove", "edit"):
            raise ValueError(f"{name}: operation is add, replace, remove or edit, and needs keep_unchanged: true")
    if k == "edit":
        import remove_shared
        if not j.get("keep_unchanged") and ("stays" in j or "neighbours" in j or "goes_too" in j):
            raise ValueError(f"{name}: stays, neighbours and goes_too require keep_unchanged: true")
        if extras := {"behind", "remove_target", "remove_belongs", "show_target", "redraw", "body_side"} & j.keys():
            if not remove_shared.wanted(j):
                raise ValueError(f"{name}: {', '.join(sorted(extras))} only for removing a thing: set keep_unchanged: true and operation: remove")
        import edit_drafts
        if {"edit_model", "drafts"} & j.keys() and not (edit_drafts.draws(j) or remove_shared.wanted(j)):
            raise ValueError(f"{name}: drafts need a fresh add, replace or remove with keep_unchanged: true")
        if "pick" in j:
            choice = j["pick"]
            if not j.get("rejoin") or not (type(choice) is int and choice >= 1 or isinstance(choice, str) and choice.strip()):
                raise ValueError(f"{name}: pick needs rejoin and a candidate ID or positive 1-based sheet number")
        if edit_drafts.draws(j):
            rows = remove_shared.removal_drafts.check(j, usual=j.get("model") or j.get("engine"))
            if any("for" in ask for ask in rows):
                raise ValueError(f"{name}: for is only used when a call removes several things")
            if any(not ask.get("prompt") for ask in rows):
                raise ValueError(f"{name}: give each add or replace draft a prompt")
    if k == "edit" and j.get("keep_unchanged"):
        import remove_shared
        _is_box = lambda b: (isinstance(b, list) and len(b) == 4 and all(type(v) is int for v in b)
                             and b[0] >= 0 and b[1] >= 0 and b[2] > b[0] and b[3] > b[1])
        parsed_regions = {}
        for rkey in ("stays", "neighbours", "goes_too"):
            if rkey in j:
                val = j[rkey]
                items = [val] if (isinstance(val, (str, dict)) or type(val) is int or _is_box(val)) else (val if isinstance(val, list) else None)
                if items is None or (not items and "rejoin" not in j):
                    raise ValueError(f"{name}: {rkey} must be an outline number, mask path, [x0,y0,x1,y1] box, element name, dict, or non-empty list")
                parsed_regions[rkey] = items
                for it in items:
                    if type(it) is int:
                        if it < 1:
                            raise ValueError(f"{name}: {rkey} outline numbers must be >= 1")
                    elif isinstance(it, str):
                        if not it.strip():
                            raise ValueError(f"{name}: {rkey} string entries must be non-empty")
                    elif _is_box(it):
                        pass
                    elif isinstance(it, dict):
                        if not any(f in it for f in ("mask", "box", "element", "number")):
                            raise ValueError(f"{name}: {rkey} dict must set number, mask, box, or element")
                        if "number" in it and (type(it["number"]) is not int or it["number"] < 1):
                            raise ValueError(f"{name}: {rkey} number must be a positive integer")
                        if "box" in it and not _is_box(it["box"]):
                            raise ValueError(f"{name}: {rkey} box must be [x0,y0,x1,y1] integers with x1 > x0 and y1 > y0")
                        if "box_mode" in it and it["box_mode"] not in ("outline", "box"):
                            raise ValueError(f"{name}: {rkey} box_mode must be 'outline' or 'box'")
                        for sk in ("mask", "element", "name", "say"):
                            if sk in it and (not isinstance(it[sk], str) or not it[sk].strip()):
                                raise ValueError(f"{name}: {rkey} {sk} must be a non-empty string")
                    else:
                        raise ValueError(f"{name}: unsupported entry in {rkey}")
        stay_items = [*(parsed_regions.get("stays") or ()), *(parsed_regions.get("neighbours") or ())]
        if stay_items and "goes_too" in parsed_regions:
            # Search boxes may overlap even when the resolved outlines do not.
            def _region_refs(items):
                refs = set()
                for it in items:
                    if type(it) is int:
                        refs.add(f"#{it}")
                    elif isinstance(it, str):
                        refs.add(" ".join(it.casefold().split()))
                    elif isinstance(it, dict):
                        if type(it.get("number")) is int:
                            refs.add(f"#{it['number']}")
                        ref = it.get("mask") or (it.get("element") if "box" not in it else None)
                        if ref:
                            refs.add(" ".join(ref.casefold().split()))
                return refs

            shared_refs = _region_refs(stay_items) & _region_refs(parsed_regions["goes_too"])
            if shared_refs:
                raise ValueError(f"{name}: stays/neighbours and goes_too cannot reference the same mask or element ({', '.join(sorted(shared_refs))}).")
        if remove_shared.wanted(j):
            if remove_shared._parse_outline_number(j.get("remove_target")) is not None and not (j.get("outlines_from") or j.get("rejoin")):
                raise ValueError(f"{name}: a numbered remove_target needs outlines_from or rejoin")
            if "own_model" in j and j["own_model"] is not False:
                raise ValueError(f"{name}: own_model is only for adding or replacing a thing")
            if "show_target" in j and (j["show_target"] not in ("words", "hole", "both")
                                       or j.get("rejoin") or j.get("outline_only")):
                raise ValueError(f"{name}: show_target is words, hole or both and needs a fresh removal draft")
            if "body_side" in j and (type(j["body_side"]) is not bool or j["body_side"] and (j.get("rejoin") or j.get("outline_only"))):
                raise ValueError(f"{name}: body_side is true or false and needs a fresh removal draft")
            if "rejoin" not in j and not j.get("outline_only") and (not isinstance(j.get("behind"), str) or not j["behind"].strip()):
                raise ValueError(f"{name}: what should appear behind the removed thing? Set behind to describe it."
                                 + (" It is needed beside your prompt too." if j.get("prompt") else ""))
            if "redraw" in j:
                if j.get("outline_only"):
                    raise ValueError(f"{name}: outline_only draws nothing. Leave out redraw.")
                try:
                    remove_shared.removal_drafts.check(j)
                except ValueError as exc:
                    raise ValueError(f"{name}: {exc}") from exc
            if "rejoin" not in j and not j.get("outline_only"):
                try:
                    remove_shared.removal_drafts.check(j, removals=[j.get("element") or "thing"] if j.get("drafts") else (),
                                                       usual=j.get("model") or j.get("engine"))
                    remove_shared.edit_model(j)
                except ValueError as exc:
                    raise ValueError(f"{name}: {exc}") from exc
            elif {"edit_model", "drafts"} & j.keys():
                raise ValueError(f"{name}: edit_model and drafts need a fresh removal draft")
            if "rejoin" in j and (not isinstance(j["rejoin"], str) or not j["rejoin"].strip()):
                raise ValueError(f"{name}: rejoin must be a non-empty path to a removal/edit folder or removal.json/changes.json")
            if "remove_belongs" in j and (not isinstance(j["remove_belongs"], list)
                                           or any(not isinstance(v, str) or not v.strip() for v in j["remove_belongs"])):
                raise ValueError(f"{name}: remove_belongs must be a list of non-empty strings")
            if j.get("batch_size", 1) > 1:
                raise ValueError(f"{name}: remove already makes multiple candidates; omit batch_size")
    if k == "edit" and "spatial_hints" in j:
        if (not j.get("keep_unchanged") or not isinstance(j["spatial_hints"], list)
                or any(h not in ("top", "bottom", "left", "right", "center") for h in j["spatial_hints"])):
            raise ValueError(f"{name}: spatial_hints must be a list of top/bottom/left/right/center with keep_unchanged: true")
    if k in ("repair", "outpaint"):
        for opt in ("seam_cut", "two_pass"):
            if opt in j and type(j[opt]) is not bool:
                raise ValueError(f"{name}: {opt} is true or false")
    if k == "edit" and "distill" in j and (type(j["distill"]) is not bool or j.get("engine") != "qwenedit"):
        raise ValueError(f"{name}: distill is a true/false option of engine qwenedit")
    if "cfg" in j and (not number(j["cfg"]) or j["cfg"] <= 0):
        raise ValueError(f"{name}: cfg must be positive")
    if k not in registry.PLUGINS and (k == "edit" or j.get("engine") == "klein") and profiles.is_distilled(j):
        bad = {"cfg", "negative"} & j.keys()
        if bad:
            raise ValueError(f"{name}: distilled {j.get('engine', 'klein')} does not use {sorted(bad)}")
    if k in looklock.CONSUMERS:
        for key in ["width", "height"]:
            if key in j and (type(j[key]) != int or j[key] < 64 or j[key] % 16):
                raise ValueError(f"{name}: use {key} divisible by 16 and >=64")
    try:
        caller_files.refuse(j, local)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    try:
        settings(j)
        check_inputs(j, used, local, slots, inspect_media=inspect_media)
        if k == "mesh":
            import mesh_views
            supplied = mesh_views.pictures(j)
            if len(supplied) > 1:
                mesh_views.prepare({n: local(p) for n, p in supplied.items() if not p.startswith(("@", "$"))})
        if k == "repaint" or k in looklock.CONSUMERS:
            looklock.inside(j, local)
        handoffs.validate(j, used, local)
    except (TypeError, KeyError, ValueError, OSError, AttributeError, IndexError) as exc:
        problem = ValueError(f"{name}: {caller_files.explain(j, local, exc)}")
        vars(problem).update(vars(exc))
        raise problem from exc


def paths(j):
    """Yield mutable locations for paths only. Never rewrite prompt or dialogue strings."""
    k = j["kind"]
    if k == "repaint" or k in looklock.CONSUMERS:
        if isinstance(j.get("lora"), str) and j["lora"].startswith("@"):
            yield j, "lora"
        for item in j.get("loras", []) if isinstance(j.get("loras"), list) else []:
            if isinstance(item, dict) and isinstance(item.get("file"), str) and item["file"].startswith("@"):
                yield item, "file"
    if k in registry.PLUGINS:
        for owner, field, _ in registry.inputs(j):
            yield owner, field
        return
    if k in DRAW and "optical_inputs" in j:
        if not isinstance(j["optical_inputs"], list):
            raise ValueError(f"optical_inputs must be a list of pictures, found {shapes.found(j['optical_inputs'])}")
        for index in range(len(j["optical_inputs"])):
            yield j["optical_inputs"], index
    if k == "glbcheck" and "compare" in j:
        yield j, "compare"
    if k == "rig":
        shapes.validate(j, {"morph_targets": shapes.MORPHS})
        for target in j.get("morph_targets", []):
            yield target, "input"
    if k == "audioloop":
        for i in range(len(j.get("stems", []))):
            yield j["stems"], i
    if k == "mesh":
        import mesh_views
        for key in mesh_views.pictures(j):
            yield j, key
    if k == "meshprep":
        for key in ("low", "cage", "decal"):
            if key in j:
                yield j, key
    if k == "dirsprite":
        for key in ("hdri", "silhouette"):
            if key in j:
                yield j, key
    if "regions" in j:
        if not isinstance(j["regions"], list) or not all(isinstance(r, dict) for r in j["regions"]):
            raise ValueError("regions must be a list of objects")
        for region in j["regions"]:
            for key in ("mask", "reference", "control"):
                if key in region:
                    yield region, key
    if k in ("diorama", "normalmap") and "depth" in j:
        yield j, "depth"
    if "recolor" in j:
        if not isinstance(j["recolor"], list) or not all(isinstance(r, dict) for r in j["recolor"]):
            raise ValueError("recolor must be a list of objects")
        for item in j["recolor"]:
            if "mask" in item:
                yield item, "mask"
            if isinstance(item.get("masks"), dict):
                for mkey in item["masks"]:
                    yield item["masks"], mkey
            if isinstance(item.get("match"), dict):
                for mkey in ("image", "mask"):
                    if mkey in item["match"]:
                        yield item["match"], mkey
    if k == "edit" and pose_edits.which(j) and isinstance(j[pose_edits.which(j)], dict):
        yield from pose_edits.paths(j)
    if k == "edit" and isinstance(j.get("transform"), list):
        for item in j["transform"]:
            for key in ("mask", "from", "from_mask"):
                if isinstance(item, dict) and key in item:
                    yield item, key
    if k == "edit" and "reference_crops" in j:
        yield from repaint.paths(j)
    if k == "edit":
        yield from seam_option.files(j)
        for rkey in ("stays", "neighbours", "goes_too"):
            if rkey in j:
                val = j[rkey]
                def _looks_like_mask_path(s):
                    return isinstance(s, str) and (
                        s.startswith(("@", "$")) or "/" in s or Path(s).suffix.lower() in RASTER
                    )
                if isinstance(val, dict) and "mask" in val:
                    yield val, "mask"
                elif _looks_like_mask_path(val):
                    yield j, rkey
                elif isinstance(val, list) and not (len(val) == 4 and all(type(v) is int for v in val)):
                    for i, it in enumerate(val):
                        if isinstance(it, dict) and "mask" in it:
                            yield it, "mask"
                        elif _looks_like_mask_path(it):
                            yield val, i
    for key in ("input", "mask", "protect", "control", "reference", "motion", "look", "base", "remove_target", "draft_mask", "rejoin", "outlines_from"):
        if key in j:
            if key == "remove_target":
                import remove_shared

                if remove_shared._parse_outline_number(j[key]) is not None:
                    continue
            if k in ("sfxvar", "litsprite") and key == "input" and isinstance(j[key], list):
                for i in range(len(j[key])):
                    yield j[key], i
            else:
                yield j, key
    if k in ("pixelize", "voxstack") and isinstance(j.get("palette"), str):
        yield j, "palette"
    if k == "dircheck" and isinstance(j.get("normals"), str):
        yield j, "normals"
    if k == "shadowproxy":
        for key in ("depth", "normal", "diorama"):
            if key in j and j[key] is not None:
                yield j, key
        if isinstance(j.get("normals"), list):
            for i, entry in enumerate(j["normals"]):
                if entry is not None:
                    yield j["normals"], i
    if k == "animexport" and "image" in j:
        yield j, "image"
    if k == "animqa" and "contact_masks" in j:
        yield j, "contact_masks"
    if k == "autotile" and "transition" in j:
        yield j, "transition"
        if "signatures" in j:
            import autotile_edges
            yield from autotile_edges.paths(j)
    if k == "qacheck" and isinstance(j.get("takes"), dict):
        for key in j["takes"]:
            yield j["takes"], key
    if k == "sfxvar":
        return
    for key in ("references", "layers", "parts", "frames", "masks", "corrections"):
        if key not in j or (key == "frames" and k not in ("atlas", "atlaspack")):
            continue
        if key == "masks" and k == "dircheck":
            continue  # A backend name, not a list of mask image paths.
        entries = j[key]
        if not isinstance(entries, list):
            raise ValueError(f"{key} must be a list")
        for i, entry in enumerate(entries):
            if key == "parts" or (key == k == "layers" and isinstance(entry, dict)):
                img_field = "image" if (k == "layers" and isinstance(entry, dict) and "image" in entry) else "input"
                if not isinstance(entry, dict) or img_field not in entry:
                    raise ValueError(f"{key}[{i}] needs input")
                yield entry, img_field
                if k == "layers" and "mask" in entry:
                    yield entry, "mask"
                if k == "layers" and "protect" in entry:
                    yield entry, "protect"
            else:
                yield entries, i


RASTER = {".png", ".jpg", ".jpeg", ".webp", ".avif", ".bmp", ".tif", ".tiff"}
SHEETS = {"animate", "particles", "atlas", "vfx3d"}


def _delivery_outputs(j, files, *, image_stem=None, tp_stem=None, glb_stem=None):
    if tp_stem and "texturepacker" in j:
        files[f"{tp_stem}.tp.json"] = "texturepacker"
        if j["texturepacker"] == "both":
            files[f"{tp_stem}.tp-array.json"] = "texturepacker"
    if image_stem:
        if "ktx2" in j:
            files[f"{image_stem}.ktx2"] = "ktx2"
        for fmt in j.get("image_formats", ()):
            files[f"{image_stem}.{fmt}"] = "image"
    if glb_stem and "glbpack" in j:
        files[f"{glb_stem}.packed.glb"] = "glb"
    return files


def frame_limit(j):
    """A clip's exact count is known only after extraction and loop trimming."""
    if j["kind"] == "cutoutrig":
        return j["count"] if "part_tree" in j or "layerset" in j else j["count"] * len(j["facings"])
    if j["kind"] == "diorama":
        return j.get("frames", diorama.DEFAULTS["frames"])
    if j["kind"] == "video":
        return j.get("frames", video.DEFAULTS["frames"])
    if j["kind"] == "interpolate":
        return None  # Determined by input length and inherited playback metadata.
    if j["kind"] == "multiview":
        return len(multiview.angles(j))
    if j["kind"] == "vid2sheet":
        return j.get("max_frames", vid2sheet.DEFAULT_MAX_FRAMES)
    if j["kind"] == "vfx3d":
        return j.get("frames", vfx3d.DEFAULT_FRAMES)
    return j.get("count", 24)


def generates_skeleton(j):
    if "views" in j or "base" in j:
        return False
    if j["kind"] == "pose":
        return "control" not in j and profiles.global_control(j)
    if j["kind"] == "edit":
        return "pose" in j or "keypoints" in j
    if j["kind"] in DRAW:
        return j.get("engine", profiles.default_engine(j)) == "klein" and ("pose" in j or "keypoints" in j)
    return False


def _view_set_outputs(j, used, local=None):
    files = {"": "views", "views.json": "views", "sheet.png": "image"}
    base = j.get("base")
    if isinstance(base, str) and base:
        if base.startswith("@"):
            src_id = base[1:].partition("/")[0]
            src_info = used.get(src_id, {})
            if isinstance(src_info, list):
                for leaf in src_info:
                    if leaf.endswith(".png") and "/" not in leaf and leaf not in ("sheet.png", "control.png", "*.png"):
                        files[leaf] = "image"
            else:
                for leaf, media in src_info.get("outputs", {}).items():
                    if leaf.endswith(".png") and "/" not in leaf and leaf not in ("sheet.png", "control.png") and media == "image":
                        files[leaf] = "image"
        elif local is not None and not base.startswith("$"):
            try:
                import design_views
                _, doc = design_views.load_base_record(local(base))
                for v in doc["views"]:
                    files[f"{v['name']}.png"] = "image"
            except (OSError, ValueError, KeyError):
                pass
    for v in j.get("views", ()):
        if isinstance(v, dict) and isinstance(v.get("name"), str):
            files[f"{v['name']}.png"] = "image"
    return files


def _output_input(value, used, local):
    if value.startswith("@"):
        key = value[1:].partition("/")[0]
        return used.get(key, {}).get("resolved", {}).get(value)
    return local(value) if local is not None else None


def _plugin_outputs(j, used, local=None):
    k = j["kind"]
    output_step = j
    ref = j.get("input")
    if k == "segment" and isinstance(ref, str) and ref.startswith("@"):
        key = ref[1:].partition("/")[0]
        if key in used and reference_type(ref, used) == "directory":
            # A directory reference selects tracking before its path exists.
            output_step = {**j, "track": True}
    return registry.outputs(output_step, resolve=lambda value: _output_input(value, used, local))


def _has_tiny_loop_preview(j, used, local):
    # A planned output is a promise. Generating this preview depends on the
    # effective input frame size and loop flag, so require inspectable input.
    if j.get("loop") is False or not isinstance(j.get("input"), str):
        return False
    try:
        source_path = _output_input(j["input"], used, local)
        if source_path is None:
            return False
        source = animqa.read_source(Path(source_path), j, local or Path, _image_header)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return bool(j.get("loop", source.loop)) and max(source.size) <= 48


def optional_outputs(j, used, local=None):
    """Declared output leaves whose presence depends on runtime input contents."""
    k = j["kind"]
    if k in registry.PLUGINS:
        return {path for path, row in _plugin_outputs(j, used, local).items() if row.get("optional")}
    return set()


def outputs(j, used, local=None):
    """Types of guaranteed main results and addressable companion files."""
    k = j["kind"]
    if k == "edit":
        j = edit_recipe.apply(j)  # a default crop adds crop.json and the evidence
    if k == "looklock":
        return {"": "look", "look.json": "look"}
    if k in registry.PLUGINS:
        files = {path: row["type"] for path, row in _plugin_outputs(j, used, local).items()}
        return {"": files[registry.primary(j)], **files}
    if k in rigging.FIELDS:
        files = {"": "glb", ("rigged.glb" if k == "rig" else "animated.glb"): "glb"}
        if j.get("morph_targets"):
            files["skeleton.json"] = "json"
        if j.get("contacts"):
            files["mapping.json"] = "json"
        return files
    if k == "dirsprite":
        return dirsprite.outputs(j)
    if k == "impostor":
        return {"": k, "impostor.json": k, **impostor.companions(j)}
    if k == "video":
        return {"": "video", "video.mp4": "video", "frames.json": "sequence", "frames": "directory"}
    if k in ("vid2sheet", "interpolate", "multiview"):
        files = {"": "sequence", "frames.json": "sequence", "frames": "directory"}
        if k == "vid2sheet":
            files.update({p: r["type"] for p, r in soft_matte.outputs(j).items()})
        elif k == "multiview" and multiview.emits_views_sheet(j):
            files["views.json"] = "views"
            files["sheet.png"] = "image"
            for vname in multiview.view_names(j):
                files[f"{vname}.png"] = "image"
        return files
    if k in (*DRAW, "pose") and ("views" in j or "base" in j):
        return _view_set_outputs(j, used, local)
    if k == "atlaspack":
        files = {"": "atlas", "atlas.json": "atlas"}
        if j.get("preview", True):
            files["preview.webp"] = "image"
        return _delivery_outputs(j, files, image_stem="atlas", tp_stem="atlas")
    if k == "animqa":
        files = {"": k, "qa.json": k, **{name: "image" for name in animqa.IMAGES}}
        if _has_tiny_loop_preview(j, used, local):
            files["loop-preview-800.png"] = "image"
        return files
    if k in SHEETS:
        files = {"": "image", "atlas.png": "image", "atlas.json": "atlas"}
        if k != "atlas":
            files["frames"] = "directory"
        if j.get("preview", True):
            files["preview.webp"] = "image"
        if k == "vfx3d" and j.get("motion_vectors"):
            files["motion_vectors.png"] = "image"
        return _delivery_outputs(j, files, image_stem="atlas", tp_stem="atlas")
    indexed = {"cels": "directory", "cels/timeline.json": "metadata"} if "indexed" in j else {}
    if k == "layers":
        p = j.get("input", "")
        unpack = p.lower().endswith(".ora") or (
            p.startswith("@") and reference_type(p, used) == "ora"
        )
        if unpack:
            return {"": "directory", "layout.json": "layout", "layers": "directory",
                    "composite.png": "image", "roundtrip.json": "metadata", **indexed}
        return {"": "ora", "layers.ora": "ora", "composite.png": "image", "layout.json": "metadata", **indexed}
    if k in ("mesh", "meshprep", "parallax"):
        leaf = {"mesh": "pass-01.glb", "parallax": "scene.glb"}.get(k, "prop.glb")
        files = {"": "glb", leaf: "glb", **({"scene.json": "scene"} if k == "parallax" else {})}
        if k == "meshprep" and "low" in j:
            files.update({"projection.json": "metadata", "rear.png": "image"})
            files.update({name + ".png": "image" for name in j.get("bake_maps", [])})
        return _delivery_outputs(j, files, glb_stem=Path(leaf).stem)
    if k == "diorama":
        return diorama.outputs(j)
    if k == "tile3d":
        return tile3d.outputs(j)
    if k in profiles.AUDIO:
        return {"": "audio", f"{k}.wav": "audio", "audio.json": "metadata",
                **{f"stem_{track}.wav": "audio" for track in j.get("stems", [])}}
    if k == "audioloop":
        parts = import_module(k).part_files(len(j.get("stems", []))) if j.get("split") else []
        return {"": "audio", "loop.wav": "audio", "audio.json": "metadata", **{p: "audio" for p in parts}}
    if k == "audiopack":
        files = import_module(k).files(j)
        return {"": k, "audiopack.json": k,
                **{name: "audio" if name.endswith(".wav") else fmt for fmt, name in files.items()}}
    if k == "audioqa":
        files = {"": "audioqa", "audioqa.json": "audioqa"}
        if j.get("spectrogram"):
            files["spectrogram.png"] = "image"
        return files
    if k == "flipbook":
        return _delivery_outputs(j, {"": "flipbook", "flipbook.json": "flipbook"}, tp_stem="flipbook")
    if k == "subtitles":
        primary, *extras = import_module(k).files(j)
        return {"": k, primary: k, **{name: "metadata" for name in extras}}
    if k in ("glbcheck","wavcheck","dircheck","qacheck"):
        return {"": k, f"{k}.json": k}
    if k == "animexport":
        return _delivery_outputs(j, {"": k, "animexport.json": k, "sheet.png": "image"}, tp_stem="animexport")
    if k == "sfxvar":
        return {"": "variations", "variations.json": "variations", "variations": "directory",
                **{leaf: "audio" for leaf in import_module(k).variation_files(j)},
                **{leaf: "audio" for leaf in import_module("transients").files(j.get("layers"))}}
    if k == "uisound":
        return {"": "uisound", "uisound.json": "uisound", "cues": "directory",
                **{leaf: "audio" for leaf in import_module(k).cue_files(j)}}
    if k == "tile":
        return _delivery_outputs(j, {"": "image", "albedo.png":"image", "repeat-check.png":"image",
                                     **({"field.json":"metadata"} if "field" in j else {})}, image_stem="albedo")
    if k == "normalmap":
        files = {"": "image", "normal.png": "image", "normalmap.json": "metadata"}
        if j.get("preview", True) and j.get("tileable", True):
            files["repeat-check.png"] = "image"
        return _delivery_outputs(j, files, image_stem="normal")
    if k == "litsprite":
        p = j["input"]
        sequence = isinstance(p, list) or (reference_type(p, used) != "image" if p.startswith("@") else
                    p.lower().endswith(".json") or (local and not p.startswith("$") and local(p).is_dir()))
        maps = ({m: "directory" for m in litsprite.MAPS} if sequence else
                {m + ".png": "image" for m in litsprite.MAPS})
        if j.get("method") == "photometric":
            maps.update(litsprite.FIT_FILES)
        return {"": k, "litsprite.json": k, **maps}
    if k == "pixelize":
        files = {"": "image", "pixel.png": "image", "pixelize.json": "palette", **indexed}
        if j.get("upscale", 1) > 1:
            files["preview.png"] = "image"
        return files
    if k == "shadowproxy":
        files = {"": "glb", "proxy.glb": "glb", "contact_shadow.png": "image", "shadowproxy.json": "shadowproxy"}
        if j.get("lit_card", True):
            files["card.glb"] = "glb"
        if j.get("diorama"):
            files["diorama_lit.glb"] = "glb"
        return files
    if k == "voxstack":
        files = {"": "image", "strip.png": "image", "stack.json": "voxstack", "slices": "directory"}
        if j.get("preview", True):
            files["preview.png"] = "image"
            files["previews"] = "directory"
        if j.get("export_vox", False):
            files["model.vox"] = "vox"
        return files
    if k == "autotile":
        files = {"": "image", "tileset.png": "image", "autotile.json": "autotile"}
        if j.get("preview", True):
            files["preview.png"] = "image"
        return files
    if k == "upscale":
        files = {"": "image", "upscaled.png": "image", "upscale.json": "metadata"}
        if "tile_size" in j:
            files.update({"tiles.json": "metadata", "coverage.png": "image", "seams.png": "image"})
        return files
    if k in profiles.REPAIR and profiles.repair_mode(j) in ("inpaint", "img2img") and "tile_size" in j:
        leaf = "retouched.png"
        files = {"": "image", leaf: "image", "tiles.json": "metadata",
                 "coverage.png": "image", "seams.png": "image"}
        if "grain_patches" in j:
            files["grain.json"] = "json"
        return files
    files = {"": "image", "pass-01.png": "image"}
    if j.get("tileable") and j["tileable"] != "raw":
        for folder in batch_dirs(Path(), j.get("batch_size", 1)):
            files[(folder / "tile_repair.json").as_posix()] = "json"
    if k in DRAW:
        import optical
        files.update(optical.outputs(j))
        _delivery_outputs(j, files, image_stem="pass-01")
    if k == "depth" and "mask" in j:
        files["depth.png"] = "image"
    if generates_skeleton(j):
        files["control.png"] = "image"
        if k == "pose" and j.get("batch_size", 1) == 1:
            files["pose.json"] = "metadata"
    if k == "edit" and j.get("keep_unchanged"):
        import remove_shared
        if remove_shared.wanted(j):
            if j.get("outline_only"):
                files.pop("pass-01.png", None)
                files.update({"outline-preview.png": "image", "removal.json": "metadata", "changes.json": "metadata",
                              "target.png": "image"})
                return files
            files.update({"removal.json": "metadata", "removal-sheet.png": "image",
                          "outline-preview.png": "image", "target.png": "image",
                          "removed.png": "image", "candidates": "directory"})
            more = remove_shared.asks(j) if remove_shared.draws(j) else [{}]
            ids = [f"{prefix}{name}_{index}{remove_shared.removal_drafts.suffix(number)}"
                   for number, ask in enumerate(more or [{}])
                   for index in range(1, len(ask.get("seeds", (0, 1))) + 1)
                   for prefix in ("", "hole_", "hole_colour_")
                   for name in ("whole", "tight")]
            for candidate in (*ids, *(f"{value}_own" for value in ids)):
                files[f"candidates/{candidate}.png"] = "image"
                files[f"candidates/{candidate}-removed.png"] = "image"
                files[f"candidates/{candidate}_tight_join.png"] = "image"
                files[f"candidates/{candidate}_tight_join-removed.png"] = "image"
                files[f"candidates/{candidate}_draft_base.png"] = "image"
                files[f"candidates/{candidate}_draft_base-removed.png"] = "image"
        import edit_drafts
        if edit_drafts.draws(j) or j.get("rejoin") and j.get("operation") in ("add", "replace"):
            files.update({"edit-sheet.png": "image", "candidates": "directory", "drafts": "directory"})
            if edit_drafts.draws(j):
                for number, ask in enumerate(remove_shared.asks(j)):
                    count = len(ask["seeds"]) if "seeds" in ask else j.get("batch_size", 2)
                    for index in range(1, count + 1):
                        sid = f"whole_{index}{remove_shared.removal_drafts.suffix(number)}"
                        files[f"candidates/{sid}.png"] = "image"
                        files[f"drafts/{sid}/changes.json"] = "metadata"
                        files[f"drafts/{sid}/sheet.png"] = "image"
                        files[f"drafts/{sid}/raw_edit.png"] = "image"
        draft_batch = 1 if edit_drafts.draws(j) else j.get("batch_size", 1)
        for folder in batch_dirs(Path(), draft_batch):
            files.update({(folder / leaf).as_posix(): kind for leaf, kind in
                          (("changes.json", "metadata"), ("mask.png", "image"), ("raw_edit.png", "image"),
                           ("target_outline.png", "image"))})
    elif pixel_edits.selected(j):
        files.update(pixel_edits.EVIDENCE)
        for i in range(2, j.get("batch_size", 1) + 1):
            files.update({f"batch/{i:04d}/{leaf}": t for leaf, t in pixel_edits.EVIDENCE.items()})
        if "recolor" in j:
            files.pop("pass-01.png")
    if k == "edit" and pixel_edits.selected(j) and not j.get("keep_unchanged"):
        files["edited.png"] = "image"
    if k == "edit" and pose_edits.which(j):
        files.pop("pass-01.png", None)
        for leaf in pixel_edits.EVIDENCE:
            files.pop(leaf, None)
        if pose_edits.which(j) != "canvas":
            files.update(pixel_edits.EVIDENCE)
        files.update(pose_edits.outputs(j))
    if k == "edit" and "transform" in j:
        import element_transform
        files.pop("pass-01.png", None)
        files.update(pixel_edits.EVIDENCE, **element_transform.EVIDENCE, **{"edited.png": "image"})
    if ("crop_context" in j or hand_repair.wanted(j)) and (k == "edit" or k in profiles.REPAIR):
        files.update(pixel_edits.EVIDENCE)
        files["crop.json"] = "json"
        if hand_repair.wanted(j):
            files["hand_repair.json"] = "json"
            if k == "edit":
                files["edited.png"] = "image"
    if k in profiles.REPAIR:
        mode = profiles.repair_mode(j)
        files["retouched.png"] = "image"
        if "grain_patches" in j:
            files["grain.json"] = "json"
            for i in range(2, j.get("batch_size", 1) + 1):
                files[f"batch/{i:04d}/grain.json"] = "json"
        if "recolor" not in j:
            files["source.png"] = "image"
        if mode != "img2img" or j.get("batch_size", 1) > 1 and "recolor" not in j:
            files["mask.png"] = "image"
    return files


def declaration(j, used, local=None):
    files = outputs(j, used, local)
    # Registry primaries are explicit. The first GLB in a legacy mesh contract
    # is the main mesh, even if a packed copy or shadow card follows.
    primary = registry.primary(j) if j["kind"] in registry.PLUGINS else ""
    if not primary and j["kind"] == "edit" and j.get("keep_unchanged") and j.get("outline_only"):
        primary = "outline-preview.png"
    if not primary and files[""] == "glb":
        primary = next(p for p in files if p and files[p] == "glb")
    import edit_drafts
    batch_count = 1 if edit_drafts.draws(j) else j.get("batch_size", 1)
    for i in range(2, batch_count + 1):
        files[f"batch/{i:04d}/{batch_leaf(j)}"] = files[""]
        if j["kind"] in DRAW and "optical_sizes" in j:
            import optical
            files.update({f"batch/{i:04d}/{k}": v for k, v in optical.outputs(j).items()})
    return {"kind": j["kind"], "outputs": files, "named": artifacts.manifest(files, primary),
            "batch_size": batch_count, "count": frame_limit(j), "step": j}


def reference(p, used):
    key, sep, tail = p[1:].partition("/")
    if key not in used or (sep and not registry.safe_leaf(tail)):
        raise ValueError(f"expected earlier step reference, got {p}")
    source = used[key]
    options = source["outputs"]
    if selection := artifacts.select(p, source):
        return selection
    if source.get("batch_size", 1) > 1 and re.fullmatch(r"batch/\d{4,}/[^/]+", tail):
        _, index, leaf = tail.split("/")
        if 2 <= int(index) <= source["batch_size"] and index == f"{int(index):04d}":
            if leaf == batch_leaf(source):
                return tail, options[""]
    if "frames" in options and re.fullmatch(r"frames/\d{4,}\.png", tail):
        n = int(Path(tail).stem)
        if (source["count"] is None or n < source["count"]) and tail == f"frames/{n:04d}.png":
            return tail, "image"
    if "foreground" in options and re.fullmatch(r"foreground/\d{3,}\.png", tail):
        return tail, "image"
    if "cels" in options and re.fullmatch(r"cels/\d{4,}\.png", tail):
        return tail, "image"
    if source["kind"] == "layers" and "layers" in options and re.fullmatch(r"layers/\d{2,}\.png", tail):
        return tail, "image"
    if "layers" in options and re.fullmatch(r"layers/\d{3}_[A-Za-z0-9_.-]+\.png", tail):
        return tail, "image"
    if "behind_plates" in options and re.fullmatch(r"behind_plates/[A-Za-z0-9_.-]+\.png", tail):
        return tail, "image"
    said = ""
    if tail.startswith("candidates/"):
        import removal_drafts
        doc = removal_drafts._report(f"@{key}") or {}
        said = removal_drafts.not_drawn(Path(tail).name.removesuffix(".png"), doc.get("failed_drafts"))
    raise ValueError(f"{p} unavailable. Use @{key} or a supported companion {sorted(set(options) - {''})[:20]}{said}")


def reference_type(p, used):
    return reference(p, used)[1]


def batch_leaf(step):
    kind = step["kind"]
    if kind == "edit" and not step.get("keep_unchanged") and (pixel_edits.selected(step) or "edited.png" in step.get("outputs", {})):
        return "edited.png"
    if kind in profiles.AUDIO:
        return kind + ".wav"
    if kind in profiles.REPAIR:
        return "retouched.png"
    return "pass-01.glb" if kind == "mesh" else "pass-01.png"


def batch_dirs(dest, size):
    """Preserve the existing primary paths. Number additional members from two."""
    yield dest
    for index in range(2, size + 1):
        yield dest / "batch" / f"{index:04d}"


def _image_header(path):
    """Check raster signatures and PNG dimensions without loading a decoder."""
    with path.open("rb") as stream:
        header = stream.read(33)
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        if (len(header) != 33 or header[8:16] != b"\0\0\0\rIHDR"
                or zlib.crc32(header[12:29]) != int.from_bytes(header[29:33], "big")):
            raise ValueError(f"invalid PNG header in {path.name}")
        size = struct.unpack_from(">II", header, 16)
        if min(size) == 0:
            raise ValueError(f"invalid PNG dimensions in {path.name}")
        return size
    # Other supported rasters have variable layouts. Defer decoding until run.
    if (header.startswith((b"\xff\xd8\xff", b"BM", b"II*\0", b"MM\0*", b"II+\0", b"MM\0+", b"/* XPM */"))
            or (header.startswith(b"RIFF") and header[8:12] == b"WEBP")
            or (len(header) >= 12 and header[4:8] == b"ftyp" and header[8:12] in (b"avif", b"avis"))):
        return None
    raise ValueError(f"unrecognized raster in {path.name}")


def _image_size(path, j, field, inspect_media):
    k = j["kind"]
    if inspect_media:
        from PIL import Image

        with Image.open(path) as im:
            png, size = im.format == "PNG", im.size
            if "recolor" in j and (k == "edit" or k in profiles.REPAIR):
                from transform import display_size

                size = display_size(im)
            blend_mask = k in ("layers", "compose") or (k == "autotile" and "signatures" in j)
            if not blend_mask and field == "mask" and im.convert("L").getbbox() is None:
                raise ValueError("empty mask, white marks the repair")
    else:
        size = _image_header(path)
        png = size is not None
    if k == "uikit" and field == "input" and size:
        from capabilities.uikit.plan import compute_layout
        compute_layout(*size, j["margins"])
    if k == "parallax" and not png:
        raise ValueError("use registered PNGs for parallax")
    if k == "tile3d" and size:
        tile3d.validate(j, size)
    if k in ("normalmap", "litsprite", "tile") and size and min(size) < 3:
        raise ValueError("expected image dimensions of at least 3x3")
    if k == "autotile" and size and min(size) < 4:
        raise ValueError("expected swatch dimensions of at least 4x4")
    if k == "autotile" and size and "signatures" in j and "tile_size" not in j and min(size) < 5:
        raise ValueError("signatures need at least 5x5 to leave space between edge strips")
    if k in profiles.REPAIR and profiles.repair_mode(j) == "inpaint" and "grain_patches" in j and field == "input":
        import grain
        grain.validate(j, j.get("target", size))
    return size


def _check_bake(path, action, inspect_media, job=None):
    import glbcheck

    if inspect_media:
        glbcheck.inspect_glb(path, require_animation=action, check_quality=False)
        return
    # The container reader uses only the stdlib. Geometry checks require NumPy.
    doc, _, _ = glbcheck._parse_glb_container(path)
    asset = doc.get("asset")
    if not isinstance(asset, dict) or not str(asset.get("version", "")).startswith("2."):
        raise ValueError("Expected glTF 2.0 asset metadata")
    for group in ("images", "buffers"):
        items = doc.get(group, [])
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise ValueError(f"Expected GLB {group} to be an array of objects")
        if any("uri" in item and not str(item["uri"]).startswith("data:") for item in items):
            raise ValueError("Provide a self-contained GLB with embedded resources")
    if action and not doc.get("animations"):
        raise ValueError("Action mode needs animation tracks embedded in the GLB")
    if job and job["kind"] == "dirsprite" and not job.get("poses"):
        dirsprite.select_clips(job, doc)


def _typed_outputs(ref, used, types):
    """Name outputs of the same step that do fit, so a caller can correct the reference at once."""
    step = ref[1:].split("/")[0]
    source = used.get(step)
    names = {v["path"] for v in artifacts.manifest(source["outputs"]).values()
             if v["type"] in types and v["path"]} if source else set()
    return ". Use " + " or ".join(f"@{step}/{n}" for n in sorted(names)[:6]) if names else ""


def check_inputs(j, used, local, slots=None, *, inspect_media=False):
    k = j["kind"]
    expected = {"meshprep":{"glb"}, "glbcheck":{"glb"}, "layers":{"ora","layout"},
                "dirsprite":{"glb"},
                "impostor":{"glb"}, "voxstack":{"glb","vox"},
                "rig":{"glb"}, "retarget":{"glb"},
                "flipbook":{"atlas"}, "subtitles":{"cues"}, "wavcheck":{"audio"}, "audiopack":{"audio"}, "audioloop":{"audio"},
                "atlas":{"directory","sequence"}, "atlaspack":{"directory","sequence"},
                "vid2sheet":{"directory","video"},
                "interpolate":{"directory","sequence"},
                "dircheck":{"atlas","directory","sequence","image"},
                "litsprite":{"image","directory","sequence"}}
    expected["animexport"] = {"atlas", "flipbook", "dirsprite"}
    expected["audio"] = {"audio"}
    expected["music"] = {"audio"}
    expected["sfxvar"] = {"audio"}
    expected["audioqa"] = {"audio", "opus", "ogg", "flac", "mp3", "aac"}
    dims = set()
    qa_source = None
    plugin = registry.PLUGINS.get(k)
    locations = registry.inputs(j) if plugin else ((obj, key, key) for obj, key in paths(j))
    for owner, field, role in locations:
        p = owner[field]
        if not isinstance(p, str) or not p.strip():
            raise ValueError(f"expected path, got {p!r}")
        types = (
            set(plugin["inputs"][role]["types"]) if plugin else
            set(import_module("model_exchange").FORMATS) if k == "glbcheck" and field == "compare" else
            {"glb"} if k == "meshprep" and field in ("low", "cage") else
            {"hdr"} if k == "dirsprite" and field == "hdri" else
            {"look"} if field == "look" else
            {"lora"} if field == "lora" or any(owner is x for x in looklock.adapters(j)) else
            {"views", "sequence", "json"} if owner is j and field == "base" else
            {"glb"} if k == "rig" else
            {"bvh", "fbx", "glb"} if k == "retarget" and field == "motion" else
            {"palette"}
            if k in ("pixelize", "voxstack") and field == "palette"
            else expected["dircheck"]
            if k == "dircheck" and field == "normals"
            else {"glb"}
            if k == "shadowproxy" and owner is j and field == "diorama"
            else {"audio"} if k in ("sfxvar", "audioloop", "audiopack", "wavcheck")
            else expected.get(k, {"image"}) if owner is j and field == "input" else {"image"}
        )
        if plugin and (refine := registry.hook(k, "input_types")):
            types = refine(j, field, role) or types
        if k == "animqa":
            types = ({"directory", "image"} if field == "contact_masks" else
                     {"image"} if "columns" in j else {"directory", "sequence", "atlas"})
        if k == "qacheck":
            types = {qacheck.INPUT_TYPES[j["media"]]}
        if k == "edit" and owner is j.get("cleanup") and field == "review":
            types = {"qacheck"}
        if k == "edit" and owner is j and field in ("rejoin", "outlines_from"):
            types = {"metadata", "json", "directory"}
        if p.startswith("$"):
            if not re.fullmatch(r"\$[A-Za-z][A-Za-z0-9_]*",p):
                raise ValueError(f"Invalid input slot {p}")
            if slots is None:
                raise ValueError(f"Bind {p} with --inputs JSON using key {p[1:]} and a project-relative path")
            # A shared slot must satisfy every consumer (image, for example,
            # is also valid for a role accepting image or sequence).
            slot = slots.get(p[1:], types)
            if isinstance(slot, (str, Path)) and types == {"ora"}:
                # A path-valued slot is a binding hint for template validation.
                # Real --inputs bindings have already been substituted by bind_inputs.
                allowed = {"ora"} if Path(slot).suffix.lower() == ".ora" else set()
            else:
                allowed = types.intersection(slot)
            if not allowed:
                raise ValueError(f"Conflicting types for {p}, expected {sorted(types)}")
            slots[p[1:]] = sorted(allowed)
            continue
        if p.startswith("@"):
            actual = reference_type(p, used)
            if actual not in types:
                raise ValueError(f"{p} gives {actual}, expected {sorted(types)}{_typed_outputs(p, used, types)}")
            source = used[p[1:].split("/")[0]]
            producer = source["kind"]
            static = ("mesh", "meshprep", "lathe", "parallax", "diorama", "shadowproxy", "tile3d")
            if ((k == "dirsprite" and (j.get("require_animation") or "clips" in j))
                    or (k == "retarget" and field == "motion")):
                if producer in static or (producer == "rig" and not j.get("poses")):
                    raise ValueError(f"{producer} is static. Supply an animated GLB")
            if k == "retarget" and field == "input" and producer in static:
                raise ValueError("Retarget requires a rigged GLB")
            if k == "rig":
                if owner is j and j.get("skeleton") == "existing":
                    if producer in static:
                        raise ValueError("Existing skeleton requires a rigged GLB")
                elif producer in rigging.FIELDS:
                    raise ValueError("Rig requires a static GLB")
            if "resolved" not in source:
                continue
            f = source["resolved"][p]
        else:
            f = local(p)
        if not f.exists():
            raise caller_files.absent(f, p)
        if k == "dircheck":
            import_module("dircheck").check_path(f, inspect_media=inspect_media, image_header=_image_header)
            continue
        if k == "animqa":
            if field == "input":
                qa_source = animqa.read_source(f, j, local, _image_header)
            else:
                animqa.read_masks(f, qa_source, local, _image_header)
            continue
        # Only the first clip supplies the default output rate. Check it before
        # video jobs allocate audio buffers, including for a local PNG directory.
        if j.get("fps") is None and ((k == "videoexport" and role == "input") or
                                     (k == "videocut" and role == "clips" and p == j["clips"][0])):
            import film_encode
            if f.is_dir():
                frames = vid2sheet.png_sequence(f)
                if not frames:
                    raise ValueError(f"{p} needs a directory of PNG frames")
                film_encode.frame_rate(vid2sheet.directory_playback(f, len(frames)).get("fps", 24))
                continue
            if f.suffix.lower() == ".json":
                meta, _ = vid2sheet.read_sequence(f, image_header=_image_header)
                film_encode.frame_rate(meta["fps"])
                continue
        if k == "edit" and owner is j and field in ("rejoin", "outlines_from"):
            if f.is_dir() or f.suffix.lower() == ".json":
                continue
            raise ValueError(f"{p} needs a removal folder or removal.json")
        if ("directory" in types and f.is_dir() and plugin
                and (accept_directory := registry.hook(k, "accept_directory")) and accept_directory(role, f)):
            continue
        if "directory" in types and f.is_dir():
            if not vid2sheet.png_sequence(f):
                raise ValueError(f"{p} needs a directory of PNG frames")
            continue
        if types == {"directory"}:
            raise ValueError(f"{p} needs a directory of PNG frames")
        if not f.is_file():
            raise ValueError(f"{p} must be a file")
        ext = f.suffix.lower()
        # A plugin can validate additional file formats after path and binding checks.
        if plugin and (accept := registry.hook(k, "accept_file")) and accept(role, f):
            continue
        if types == {"hdr"} and k == "dirsprite":
            from capabilities.environment.plan import accept_file
            if not accept_file("input", f):
                raise ValueError("hdri requires Radiance HDR or EXR")
            continue
        if k == "glbcheck" and field == "compare":
            if ext[1:] not in types:
                raise ValueError(f"Compare with one of {sorted(types)}")
        elif "asset25d" in types and ext == ".json":
            import asset25d
            import json
            asset25d.validate(json.loads(f.read_text(encoding="utf-8-sig")), f.parent)
        elif "image" in types and not (ext == ".json" and types & {"sequence", "layerset", "json"}):
            if ext not in RASTER and not (k == "tile3d" and ext == ".xpm"):
                raise ValueError(f"{p} needs a raster image")
            if k == "qacheck":
                continue  # Decode per take so a corrupt image can be reported alongside the others.
            size = _image_size(f, j, field, inspect_media)
            # Region guides and reference crops use their own coordinate spaces.
            registered = field in ("input", "mask", "protect", "remove_target") and (owner is j or "recolor" in j)
            if (size and not (k == "cutout" and role == "backdrop_drafts")
                    and (k not in ("edit", *profiles.REPAIR) or registered)):
                dims.add(size)
        elif "video" in types:
            if ext not in vid2sheet.VIDEO_FORMATS:
                raise ValueError(f"{p} needs MP4, WebM or a PNG directory")
        elif owner is j and field == "base":
            if ext != ".json":
                raise ValueError(f"{p} needs a views.json or frames.json file")
        elif "sequence" in types:
            if ext != ".json":
                raise ValueError(f"{p} needs a PNG directory or frames.json")
            vid2sheet.read_sequence(f, image_header=None if inspect_media else _image_header)
        elif k == "audioqa" and ext in (".opus", ".ogg", ".flac", ".m4a", ".mp3"):
            pass
        elif "audio" in types:
            if ext != ".wav":
                raise ValueError(f"{p} needs a 16- or 24-bit PCM WAV")
            if k in ("music", "audio"):
                acestep.source_span(j, f)
        elif k == "retarget" and field == "motion":
            if ext not in (".fbx", ".glb", ".bvh"):
                raise ValueError("Motion needs BVH, FBX or GLB")
            if ext == ".glb":
                _check_bake(f, True, False)
        elif "glb" in types or "vox" in types:
            # A VRM 1.0 file is a GLB with VRMC_vrm metadata.
            if "glb" in types and ext in (".glb", ".vrm"):
                if k in ("dirsprite", "impostor", "voxstack"):
                    _check_bake(f, j.get("require_animation") or ("clips" in j and not j.get("poses")), inspect_media, j)
                if k in rigging.FIELDS:
                    _check_bake(f, False, False)
            elif "vox" in types and ext == ".vox":
                import_module("voxstack").check_vox_header(f)
            else:
                raise ValueError(f"{p} needs a self-contained GLB" + (" or MagicaVoxel .vox" if "vox" in types else ""))
        elif types == {"lora"}:
            if ext != ".safetensors":
                raise ValueError(f"{p} needs a .safetensors LoRA")
        elif "palette" in types:
            if ext not in {".hex", ".txt", ".gpl", ".json", ".png"}:
                raise ValueError(f"{p} needs a .hex, .txt, .gpl, .json or .png palette file")
        elif types == {"ora"} and ext != ".ora":
            raise ValueError(f"{p} needs an .ora file")
        elif plugin and (validate_file := registry.hook(k, "validate_file")):
            validate_file(role, f)
        elif ext != ".json" and not ("ora" in types and ext == ".ora"):
            raise ValueError(f"{p} expected {sorted(types)}")
    if len(dims)>1 and ((k == "diorama" and "masks" in j) or (k == "litsprite" and litsprite.method(j) == "photometric")):
        raise ValueError("Expected registered images of equal dimensions")
    if len(dims)>1 and (k in ("parallax", "upscale", "autotile", "depth", "edit",
                              "cutout", "maskparts", "vid2sheet")
                        or (k in profiles.REPAIR and profiles.repair_mode(j) in ("inpaint", "img2img"))):
        raise ValueError("source image dimensions must match")


def number(n):
    return type(n) in (float, int) and math.isfinite(n)


def settings(j):
    k = j["kind"]
    if "method" in j and (k == "repaint" or k in profiles.REPAIR):
        repaint.check_method(j)
    if k in DRAW and ("optical_sizes" in j or "optical_inputs" in j):
        import optical
        optical.validate(j)
    if k in (*DRAW, "pose") or (k == "edit" and "size" in j):
        profiles.canvas_size(j)
    if k == "layers":
        import indexed
        indexed.validate(j)
    if k in profiles.REPAIR:
        mode = profiles.repair_mode(j)
        if mode not in profiles.REPAIR_ALIASES:
            raise ValueError(f"choose mode from {list(profiles.REPAIR_ALIASES)}")
        bad_mode = (j.keys() & ALL_REPAIR_MODE_FIELDS) - REPAIR_MODE_FIELDS[mode]
        if bad_mode:
            raise ValueError(f"{sorted(bad_mode)} incompatible with repair mode {mode}")
    if k == "upscale":
        import upscale
        upscale.validate(j)
    if (k == "upscale" and not upscale.cpu_engine(j)) or (k in profiles.REPAIR and profiles.repair_mode(j) in ("inpaint", "img2img")):
        import refine
        refine.validate(j)
    if k in profiles.REPAIR and profiles.repair_mode(j) == "inpaint" and "grain_patches" in j:
        import grain
        grain.validate(j, j.get("target"))
    if k in ("layers", "animate"):
        shapes.validate(j, shapes.LEGACY[k])
    if k == "animate":
        shapes.animation(j)
        if "pixel_exact" in j and j["pixel_exact"] is not None and type(j["pixel_exact"]) is not bool:
            raise ValueError("pixel_exact must be true, false, or null")
    if k == "layers":
        import compose as _compose
        for layer in j.get("layers", []):
            if isinstance(layer, dict):
                _compose.canonical_blend(layer.get("blend", "normal"))
    if k == "layers" and any(isinstance(layer, dict) and not 0 <= layer.get("opacity", 1) <= 1
                             for layer in j.get("layers", [])):
        raise ValueError("layer opacity must be in 0..1")
    if k in looklock.CONSUMERS:
        looklock.validate_options(j)
    if k in rigging.FIELDS:
        return rigging.validate(j)
    if k in registry.PLUGINS:
        return registry.validate(j)
    if k == "multiview":
        return multiview.validate(j)
    def choice(key, options):
        if key in j and (isinstance(j[key], (dict, list)) or j[key] not in options):
            raise ValueError(f"choose {key} from {list(options)}")

    choice("prediction", ("eps", "v_prediction", "lcm", "x0"))
    if "clip_skip" in j and (type(j["clip_skip"]) is not int or not 1 <= j["clip_skip"] <= 24):
        raise ValueError("clip_skip must be an integer in 1..24")
    if "shift" in j and (not number(j["shift"]) or j["shift"] <= 0):
        raise ValueError("shift must be positive")
    if "guidance" in j and (not number(j["guidance"]) or j["guidance"] <= 0):
        raise ValueError("guidance must be positive")
    if "vae" in j:
        profiles.relative_file("vae", j["vae"])
    if k in profiles.IMAGE_KINDS:
        family = profiles.metadata(name)["family"] if (name := profiles.model_id(j)) else None
        if "checkpoint" in j:
            profiles.relative_file("checkpoint" if "checkpoint" in profiles.BASE.get(family, ()) else "denoiser", j["checkpoint"])
        if family and (why := repair_families.refused(family, j)):
            raise ValueError(why)
    for field in ("prompt", "text", "voice", "language", "instruction", "sampler", "scheduler"):
        if field in j and (not isinstance(j[field], str) or not j[field].strip()):
            raise ValueError(f"{field} must be nonempty text")
    if k != "pixelize" and ("sampler" in j or "scheduler" in j):
        from choice import check_names
        check_names(j)
    for field in ("style", "negative"):
        if field in j and not isinstance(j[field], str):
            raise ValueError(f"{field} must be text")
    for field in ("preview", "loop", "cutout", "clean_haze", "restore_drawn", "plain_background", "tileable", "remesh", "sky_clip", "allow_open", "zsnr", "use_tuned_profile",
                  *(("redraw",) if k == "tile" else ())):
        if field in j and type(j[field]) is not bool:
            raise ValueError(f"{field} must be boolean")
    for opt in ("clean_haze", "restore_drawn", "cutout_engine"):
        if k in profiles.IMAGE_KINDS and opt in j and not j.get("cutout"):
            raise ValueError(f"{opt} requires cutout=true")
    if "cutout_engine" in j:
        import cutout
        available = (*cutout.MODEL_ENGINES, *cutout.CPU_ENGINES)
        if j["cutout_engine"] not in available:
            raise ValueError(f"cutout_engine must be one of {', '.join(available)}. Use a separate cutout step for backdrop.")
    if k in EXTENSIONS or k in ("vid2sheet", "video", "interpolate", "atlaspack", "dirsprite", "diorama", "impostor", "tile3d"):
        import_module(k).validate(j)
        return
    if {"texturepacker", "ktx2", "image_formats", "glbpack"} & j.keys():
        import webformats
        webformats.validate_delivery_options(j)
    for field in ("steps", "count", "amount", "columns", "samples", "faces", "resolution", "batch_size"):
        if field in j and (type(j[field]) is not int or j[field] <= 0):
            raise ValueError(f"{field} must be a positive integer")
    if "inpaint_latent" in j and j["inpaint_latent"] not in ("vae_inpaint", "noise_mask"):
        raise ValueError("inpaint_latent must be vae_inpaint or noise_mask")
    for field in ("padding", "grow", "overlap", "feather", "work_pixels"):
        if field in j and (type(j[field]) is not int or j[field]<0):
            raise ValueError(f"{field} must be a nonnegative integer")
    for field in ("fps","intensity","radius","scale","figure_scale","spacing","height"):
        if field in j and (not number(j[field]) or j[field]<=0):
            raise ValueError(f"{field} must be positive")
    if k in DRAW:
        choice("engine", profiles.FAMILIES[k])
    if "regions" in j:
        import regions
        regions.validate(j)
        if k == "pose" and not profiles.global_control(j) and {"control_type", "controlnet", "strength"} & j.keys():
            raise ValueError("place regional guide options inside each region")
    if k == "edit" or (k in profiles.REPAIR and profiles.repair_mode(j) == "img2img"):
        pixel_edits.validate(j)
    if k == "edit":
        choice("engine", profiles.FAMILIES["edit"])
    if k == "edit":
        edit_recipe.validate(j)
        j = edit_recipe.apply(j)  # the crop options are checked on the step the renderer draws, default context included
    if k == "edit" or k in profiles.REPAIR:
        crop_job = j
        if k == "edit" and type(j.get("element")) is int:
            # The whole-edit outline number was validated above; it is not a segmentation prompt.
            crop_job = {key: val for key, val in j.items() if key != "element"}
        repaint.validate_crop_options(crop_job)
        if "hand_repair" in j:
            hand_repair.validate(j)
    if k == "edit":
        import element_transform
        element_transform.validate(j)
        pose_edits.validate(j)
    if k in profiles.REPAIR and profiles.repair_mode(j) == "img2img" and "input_tint" in j:
        if not isinstance(j["input_tint"], str) or not re.fullmatch("#[0-9a-fA-F]{6}", j["input_tint"]):
            raise ValueError("input_tint must be a #rrggbb midtone")
    if k in profiles.REPAIR:
        choice("engine", repair_families.serving(k, "inpaint") if profiles.repair_mode(j) == "inpaint" or j.get("method") == "fill"
               else repair_families.NATIVE)
        repaint.validate_zimage(j)
    if k == "depth":
        depth_map.validate(j)
        if "mask" in j and not j.get("sky_clip"):
            raise ValueError("depth mask requires sky_clip=true")
        if j.get("sky_clip") and "mask" not in j and not depth_map.small(j) and profiles.files(j) == profiles.BASE["depth"]:
            raise ValueError("DA3 Base needs a sky mask for sky_clip. Use mask or a Mono/Metric profile, "
                             "or leave sky_clip out")
    if k in profiles.REPAIR and profiles.repair_mode(j) == "outpaint" and "pad" in j:
        pad = j["pad"]
        if not isinstance(pad,list) or len(pad)!=4 or not all(type(n) is int and n>=0 for n in pad) or not any(pad):
            raise ValueError("pad needs four nonnegative pixel counts [left, top, right, bottom], at least one positive")
    if "denoise" in j and (not number(j["denoise"]) or not 0<=j["denoise"]<=1):
        raise ValueError("denoise must be in 0..1")
    if k in profiles.REPAIR and profiles.repair_mode(j) == "outpaint":
        choice("prefill", ("gray", "grey", "edge", "reflect", "blur", "pattern"))
        if j.get("prefill") == "reflect" and j.get("denoise", profiles.REPAIR_DENOISE["outpaint"]) >= 1:
            raise ValueError("Reflected outpaint requires denoise below 1 to retain the prefill")
    if k == "pose":
        choice("reference_stage", REFERENCE_STAGES)
        choice("reference_fit", REFERENCE_FITS)
        choice("role", REFERENCE_ROLES)
        if j.get("control_type", "pose") != "pose" and "control" not in j:
            raise ValueError("depth and canny need a prepared control image")
        if "reference" not in j and {"weight", "denoise", "reference_stage", "reference_fit", "role"} & j.keys():
            raise ValueError("weight, denoise, reference_stage, reference_fit and role require reference")
        if j.get("reference_stage") == "initial" and "denoise" in j:
            raise ValueError("denoise requires a refinement pass")
        for field, low, high in (("strength", 0, 10), ("weight", -1, 3)):
            if field in j and (not number(j[field]) or not low <= j[field] <= high):
                raise ValueError(f"{field} must be in {low}..{high}")
    if k in (*DRAW, "pose") and any(f in j for f in ("views", "base", "recolor", "consistency", "yaw")):
        import design_views
        design_views.validate_step(j)
    if k in (*DRAW, "pose", "edit") and "views" not in j:
        from pose_lib import POSES
        choice("pose", POSES)
        if k in DRAW and ("pose" in j or "keypoints" in j) and j.get("engine", profiles.default_engine(j)) != "klein":
            raise ValueError("pose and keypoints on image require engine klein; use kind pose for SDXL ControlNet")
        if "yaw" in j:
            if not generates_skeleton(j) or "keypoints" in j:
                raise ValueError("yaw applies to named pose skeletons only")
            if not number(j["yaw"]) or not -360 <= j["yaw"] <= 360:
                raise ValueError("yaw must be in -360..360")
        if "figure_scale" in j and not generates_skeleton(j):
            raise ValueError("figure_scale applies to generated skeletons only")
        if len({"control","pose","keypoints"} & set(j))>1:
            raise ValueError("use one of pose, keypoints or control")
        if "keypoints" in j:
            pts = j["keypoints"]
            if not isinstance(pts,list) or len(pts)!=18 or any(not isinstance(p,list) or len(p)!=3 or
                not all(number(v) and 0<=v<=1 for v in p) for p in pts):
                raise ValueError("keypoints needs 18 normalized [x,y,confidence] triples")
    if k in profiles.AUDIO and "seconds" in j and (not number(j["seconds"]) or not 0.05 <= j["seconds"] <= 180):
        raise ValueError("seconds must be in 0.05..180")
    if "ending" in j and k in profiles.AUDIO:
        if j["ending"] not in ("auto", "cut"):
            raise ValueError("ending must be auto or cut")
        if j["ending"] == "auto" and (j.get("loop") or profiles.audio_mode(j) != "music"
                                      or j.get("trim_db") is not None or j.get("trim_start") or j.get("input") is not None):
            raise ValueError("ending=auto is for generated one-shot music without trim_db, trim_start or source edits")
    if k in profiles.AUDIO and j.get("trim_db") is not None:
        if not number(j["trim_db"]) or not -120 <= j["trim_db"] < 0:
            raise ValueError("trim_db must be in -120..0 dB relative to the peak")
        if j.get("loop"):
            raise ValueError("trim_db is for one-shots. Loops keep their length")
    if k in profiles.AUDIO and j.get("trim_start") is not None:
        if type(j["trim_start"]) is not bool:
            raise ValueError("trim_start must be true or false")
        if j["trim_start"] and j.get("loop"):
            raise ValueError("trim_start is for one-shots. Loops keep their length")
        if j["trim_start"] and j.get("trim_db") is not None:
            raise ValueError("use either trim_start or trim_db, not both")
    if k in profiles.AUDIO:
        allowed_engines = (
            ("stable_audio", "moss") if k == "sfx"
            else (*acestep.ENGINES, "stable_audio") if k == "music"
            else (*acestep.ENGINES, "stable_audio", "moss")
        )
        choice("engine", allowed_engines)
        if "steps" in j and acestep.is_ace(j):
            raise ValueError("steps on audio applies to stable_audio and moss")
        acestep.validate(j)
        if acestep.edit_mode(j) not in ("generate", "sfx", "music") and j.get("batch_size", 1) != 1:
            raise ValueError("Audio source edits produce one take per step")
    if k in SHEETS:
        if j.get("fps",24)>1000:
            raise ValueError("fps cannot exceed 1000")
        if "pivot" in j:
            pivot = j["pivot"]
            if not isinstance(pivot,list) or len(pivot)!=2 or not all(number(v) and 0<=v<=1 for v in pivot):
                raise ValueError("pivot must be a normalized pair")
        if "durations_ms" in j:
            durations = j["durations_ms"]
            if not isinstance(durations,list) or not durations or not all(type(n) is int and n>0 for n in durations):
                raise ValueError("durations_ms needs positive integers")
            count = len(j.get("frames",durations)) if k=="atlas" else frame_limit(j)
            if len(durations)!=count:
                raise ValueError("expected one duration per frame")
        if k == "atlas" and "frame_names" in j:
            names = j["frame_names"]
            if not isinstance(names, list) or not names or any(not isinstance(v, str) or not v.strip() for v in names):
                raise ValueError("frame_names must be a nonempty list of strings")
            if len(set(v.strip() for v in names)) != len(names):
                raise ValueError("frame_names must be unique")
            if "frames" in j and isinstance(j["frames"], list) and len(names) != len(j["frames"]):
                raise ValueError("expected one frame_name per frame")
    if k in ("animate","particles","layers") and "size" in j:
        size=j["size"]
        if not isinstance(size,list) or len(size)!=2 or not all(type(x) is int and x>0 for x in size):
            raise ValueError("size must be [width,height] in pixels")
    if k in ("particles", "vfx3d"):
        if "effect" in j and "preset" in j:
            raise ValueError("use effect or deprecated preset exclusively")
        effects = sprites.PARTICLE_EFFECTS if k == "particles" else vfx3d.EFFECTS
        choice("effect", effects)
        choice("preset", effects)
        if "color" in j:
            if "palette" in j or not isinstance(j["color"], str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", j["color"]):
                raise ValueError("use color #rrggbb or palette exclusively")
        if "palette" in j:
            palette=j["palette"]
            if not isinstance(palette,list) or len(palette)!=3 or not all(isinstance(c,str) and re.fullmatch(r"#[a-fA-F0-9]{6}",c) for c in palette):
                raise ValueError("use three #rrggbb colors")
    if k=="vfx3d":
        vfx3d.validate(j)
    if k=="mesh":
        choice("matte", ("auto","alpha","birefnet"))
        choice("resolution", (512,1024))
        choice("material", ("clay","vertex","pbr"))
        choice("texture_size", (1024,2048))
    if k == "tile":
        if "size" in j:
            if "field" not in j:
                raise ValueError("size on tile sets the canvas of a procedural field (requires field); to resize a tiled picture, use upscale or transform")
            if not isinstance(j["size"], list) or len(j["size"]) != 2 or any(type(n) is not int or n < 3 for n in j["size"]):
                raise ValueError("Use size [width,height] of at least 3x3 with field")
        if "input" not in j and "size" not in j:
            raise ValueError("missing input or field size")
        if "field" in j and "redraw" in j or {"prompt", "model"} & j.keys() and not j.get("redraw"):
            raise ValueError("redraw needs an input picture, and prompt and model belong to redraw=true")
        if "edit_engine" in j:
            if not j.get("redraw"):
                raise ValueError("edit_engine belongs to redraw=true")
            if profiles.metadata(j["edit_engine"])["family"] != "klein":
                raise ValueError("edit_engine for a tile redraw must be klein: it alone generates a repeating texture that follows a picture")
        if "field" in j:
            import surface_fields
            surface_fields.validate_field(j["field"], "input" in j)
    if k=="meshprep":
        if j.keys() & {"cage", "pivot", "uv_set", "uv_tile", "decal", "bake_maps"} and "low" not in j:
            raise ValueError("Supplied bake options require low")
        if "low" in j and "height" in j:
            raise ValueError("low retains source scale, omit height")
        if "uv_set" in j and (type(j["uv_set"]) is not int or j["uv_set"] < 0):
            raise ValueError("Expected zero-based uv_set")
        for key, count in (("pivot", 3), ("uv_tile", 2)):
            if key in j and (not isinstance(j[key], list) or len(j[key]) != count or
                             not all(number(v) if key == "pivot" else type(v) is int for v in j[key])):
                raise ValueError(f"Expected {count} coordinates for {key}")
        maps = j.get("bake_maps", [])
        if (not isinstance(maps, list) or not all(m in ("curvature", "thickness", "ids") for m in maps)
                or len(set(maps)) != len(maps)):
            raise ValueError("bake_maps supports curvature, thickness and ids")
        for field in PROJECTION_LIMITS:
            value = j.get(field)
            if value is not None and (not number(value) or not 0 <= value <= 1):
                raise ValueError(f"{field} must be a fraction from 0 to 1")
        for field, lower, upper in (("max_triangles", 4, 200000), ("texture_size", 64, 4096)):
            if field in j and (type(j[field]) is not int or not lower <= j[field] <= upper):
                raise ValueError(f"{field} must be an integer in {lower}..{upper}")
    if k=="parallax":
        crop=j.get("crop",1)
        if not number(crop) or not 0<crop<=1:
            raise ValueError("crop must be in (0,1]")
        if "depths" in j:
            depths=j["depths"]
            if not isinstance(depths,list) or not depths or len(depths)!=len(j["layers"]) or not all(map(number,depths)) or depths[-1]!=0 or depths!=sorted(depths,reverse=True):
                raise ValueError("depths must match layers, non-increasing to zero")
