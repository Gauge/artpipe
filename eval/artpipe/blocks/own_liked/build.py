"""Render original one-pass scenes and their staged validation counterparts."""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/artpipe"))
from broker_runner import gpu
from comfy_server import LOCAL, PORT, PromptError, api
from main import stage
from model_records import graph_defaults
from visual import Graph

STYLES = {
    "klein": "A hand-painted storybook illustration in gouache. Warm, textured colours with crisp silhouettes.",
    "zimage": "A detailed editorial illustration with flat, opaque colour, clean ink contours, and restrained shading.",
    "pony": "Clean flat cartoon, bold contours, limited palette, subtle paper grain",
    "illustrious": "An animated film background and cel illustration, with soft block shadows and clean contours.",
    "noobai": "A hand-painted animation cel with precise outlines and luminous colour.",
    "sdxl": "Natural perspective, painterly editorial illustration, softly textured brushwork",
    "flux": "A realistic editorial photograph with diffuse light and clear material details.",
    "chroma": "Vintage ink and wash illustration, economical strokes, limited earth-tone palette.",
}
SCENES = (
    ("orchard", "A ground-level view of an empty hilltop orchard, low stone walls and an open patch of grass in the centre.",
     "A mint-green, four-legged rock creature with a broad shell stands on the grass in the centre.",
     "A low copper watering can in the near foreground partly hides the creature's two front feet."),
    ("workshop", "A front view inside an empty tool workshop, warm wooden walls, jars on a high shelf and clear tiled floor in the centre.",
     "A compact yellow cart with four wheels and a long crank stands on the floor in the centre.",
     "A dark wooden toolbox in the near foreground partly hides the cart's front wheel."),
    ("conservatory", "A front view inside an empty conservatory, pale stone floor, broad glass panels and ferns against the side walls.",
     "A 45-year-old groundskeeper in a navy work jacket, full-length trousers and boots stands in the middle, holding a cloth bag.",
     "A shallow terracotta planter in the near foreground partly hides the groundskeeper's boots."),
    ("alpine", "A low-angle view of an empty alpine clearing, with a trail, pale outcrops and pines at the margins.",
     "A tawny mountain hare sits upright in the middle of the trail.",
     "A tuft of dry golden bunchgrass in the near foreground partly hides the hare's forefeet."),
    ("depot", "A straight-on view into an empty tram depot with rails, signs, coils of rope and stacked containers at the side.",
     "An upright steel service robot with broad treads stands between the rails in the middle.",
     "A red metal barrier in the near foreground partly hides the robot's treads."),
    ("studio", "A straight-on view inside an empty pottery studio, with a white plaster wall, shelves and a long workbench.",
     "A large olive-green pot with a wide foot sits in the middle of the bench.",
     "A low tin of brushes near the front edge of the bench partly hides the foot of the pot."),
)
SETUPS = {
    "klein": {"family": "Flux.2 Klein 4B", "source_example": 130176809, "size": (1024, 1024),
              "sampler": "euler", "scheduler": "normal", "steps": 12, "cfg": 1.0, "cases": (0, 1, 2)},
    "zimage": {"family": "ZImageTurbo", "source_example": 122725402, "size": (832, 1216),
               "sampler": "euler", "scheduler": "normal", "steps": 9, "cfg": 1.0, "cases": (3, 4, 5)},
    "pony": {"family": "Pony", "source_example": 12393448, "size": (832, 1216), "sampler": "euler_ancestral",
             "scheduler": "normal", "steps": 19, "cfg": 4.0, "clip_skip": 2,
             "checkpoint": "pony-diffusion-v6-xl/v6.safetensors"},
    "illustrious": {"family": "Illustrious", "source_example": 97017376, "size": (832, 1216),
                    "sampler": "dpmpp_2m", "scheduler": "karras", "steps": 40, "cfg": 7.0, "clip_skip": 2,
                    "checkpoint": "ownset-illustrious/Plant Milk-Hemp 2.safetensors"},
    "noobai": {"family": "NoobAI", "source_example": 90517645, "size": (832, 1216),
               "sampler": "euler_ancestral", "scheduler": "normal", "steps": 19, "cfg": 5.0, "clip_skip": 2,
               "checkpoint": "ownset-noobai/NoobAI-XL-v1.1.safetensors", "split": "held_back",
               "commercial_images": False},
    "sdxl": {"family": "SDXL 1.0", "source_example": 15234021, "size": (832, 1216),
             "sampler": "dpmpp_2m", "scheduler": "karras", "steps": 25, "cfg": 8.0, "clip_skip": 2,
             "checkpoint": "ownset-sdxl/SDXLFaetastic_v24.safetensors",
             "loras": [{"file": "ownset-faetastic-details/SDXLFaeTastic2400.safetensors", "weight": 0.8,
                         "version": 293991, "sha256": "1cf798aca8e6193a26a08dd5b29290e76e440a01951fd03b8a697d5fe5369610"}]},
    "chroma": {"family": "Chroma", "source_example": 98499784, "size": (832, 1216),
               "sampler": "res_multistep", "scheduler": "beta", "steps": 27, "cfg": 4.0, "clip_skip": 1,
               "split": "held_back"},
    "flux": {"family": "Flux.1 D", "source_example": 37146039, "size": (896, 1152),
             "sampler": "euler", "scheduler": "normal", "steps": 33, "cfg": 3.0, "split": "held_back"},
}

def write_json(path, value):
    partial = path.with_suffix(".json.part")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.replace(path)

def save_png(image, path):
    partial = path.with_suffix(".png.part")
    image.save(partial, format="PNG")
    partial.replace(path)

def mask_image(size, bounds):
    result = Image.new("L", size)
    box = tuple(round(p * d) for p, d in zip(bounds, size * 2))
    ImageDraw.Draw(result).rounded_rectangle(box, radius=min(size) // 24, fill=255)
    return result.filter(ImageFilter.GaussianBlur(min(size) / 100))

def graph_for(engine, setup, seed, text, source=None, mask=None, *, replace=False, negative="", init=None):
    width, height = setup["size"]
    g = Graph()
    if "checkpoint" in setup:
        model = g("CheckpointLoaderSimple", ckpt_name=setup["checkpoint"])
        clip, vae = [model[0], 1], [model[0], 2]
        if setup.get("clip_skip", 1) > 1:
            clip = g("CLIPSetLastLayer", clip=clip, stop_at_clip_layer=-setup["clip_skip"])
    elif engine == "chroma":
        model = g("UNETLoader", unet_name="Chroma1-HD-fp8mixed.safetensors", weight_dtype="default")
        clip = g("CLIPLoader", clip_name="t5xxl_fp8_e4m3fn_scaled.safetensors", type="chroma")
        vae = g("VAELoader", vae_name="ae.safetensors")
    elif engine == "flux":
        model = g("UNETLoader", unet_name="flux1-dev/flux1-dev.safetensors", weight_dtype="fp8_e4m3fn")
        clip = g("DualCLIPLoader", clip_name1="clip-l-flux/clip_l.safetensors",
                 clip_name2="t5xxl_fp8_e4m3fn_scaled.safetensors", type="flux")
        vae = g("VAELoader", vae_name="ae.safetensors")
    else:
        model, clip, vae = g.weights(engine, {"kind": "image", "engine": engine})
    if setup.get("vae"):
        vae = g("VAELoader", vae_name=setup["vae"])
    for lora in setup["loras"]:
        loaded = g("LoraLoader", model=model, clip=clip, lora_name=lora["file"],
                   strength_model=lora["weight"], strength_clip=lora["weight"])
        model, clip = loaded, [loaded[0], 1]
    if engine == "zimage":
        shift = graph_defaults("zimage")["shift"]
        model = g("ModelSamplingAuraFlow", model=model, shift=shift)
    pos = g("CLIPTextEncode", clip=clip, text=text)
    if engine == "flux":
        pos = g("FluxGuidance", conditioning=pos, guidance=3.5)
    neg = (g("ConditioningZeroOut", conditioning=pos) if engine == "klein" and not negative
           else g("CLIPTextEncode", clip=clip, text=negative))
    if init is not None:
        input_cache = Path(__file__).resolve().parents[4] / "output"
        input_cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ownset-draft-", dir=input_cache) as temp:
            local_draft = Path(temp) / init.name
            shutil.copyfile(init, local_draft)
            draft = g.load(stage(local_draft))
        latent = g("VAEEncode", pixels=draft, vae=vae)
    elif source is None:
        latent_type = {"klein": "EmptyFlux2LatentImage", "zimage": "EmptySD3LatentImage",
                       "chroma": "EmptySD3LatentImage", "flux": "EmptySD3LatentImage"}.get(engine, "EmptyLatentImage")
        latent = g(latent_type, width=width, height=height, batch_size=1)
    else:
        image = g.load(stage(source))
        selection = g("LoadImageMask", image=stage(mask), channel="red")
        if replace:
            latent = g("VAEEncodeForInpaint", pixels=image, vae=vae, mask=selection, grow_mask_by=0)
        else:
            latent = g("VAEEncode", pixels=image, vae=vae)
            latent = g("SetLatentNoiseMask", samples=latent, mask=selection)
    denoise = setup["init_denoise"] if init is not None else (1.0 if source is None or replace else 0.83)
    samples = g("KSampler", model=model, positive=pos, negative=neg, latent_image=latent,
                steps=setup["steps"], cfg=setup["cfg"], sampler_name=setup["sampler"],
                scheduler=setup["scheduler"], denoise=denoise, seed=seed)
    return g.save(g("VAEDecode", samples=samples, vae=vae))

def render(graph, dest, cancelled, deadline):
    record = dest.with_suffix(".json")
    graph[str(len(graph))]["inputs"]["filename_prefix"] = "ownset/" + dest.parent.name + "/" + dest.stem
    prompt_id = None
    if record.is_file():
        prior = json.loads(record.read_text())
        if prior["graph"] != graph:
            raise ValueError(f"Saved graph differs for {dest}; choose a new output folder")
        if dest.is_file():
            return
        prompt_id = prior["prompt_id"]
        history = api(f"/history/{prompt_id}").get(prompt_id)
        if not history:
            pending = api("/queue")
            active = pending["queue_running"] + pending["queue_pending"]
            if not any(row[1] == prompt_id for row in active):
                prompt_id = None
    if prompt_id is None:
        try:
            prompt_id = api("/prompt", {"prompt": graph})["prompt_id"]
        except PromptError as error:
            write_json(dest.parent / f"{dest.stem}_validation_error.json", error.payload)
            raise
        write_json(record, {"prompt_id": prompt_id, "graph": graph})
    while time.monotonic() < deadline and not cancelled.is_set():
        history = api(f"/history/{prompt_id}").get(prompt_id)
        if history:
            if history["status"]["status_str"] != "success":
                write_json(dest.parent / "error.json", history["status"])
                raise RuntimeError(f"ComfyUI failed {dest.parent.name}/{dest.stem}: {prompt_id}")
            output = history["outputs"][str(len(graph))]["images"][0]
            query = urlencode({key: output[key] for key in ("filename", "subfolder", "type")})
            partial = dest.with_suffix(".png.part")
            with urlopen(f"http://127.0.0.1:{PORT}/view?{query}", timeout=60) as response, partial.open("wb") as file:
                shutil.copyfileobj(response, file)
            partial.replace(dest)
            print(dest, flush=True)
            return
        time.sleep(1)
    api("/queue", {"delete": [prompt_id]})
    raise TimeoutError(f"Stopped waiting for own prompt {prompt_id}; check its history before retrying.")

def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")

def paste(source, proposal, mask):
    result = Image.composite(proposal, source, mask)
    outside = mask.point(lambda value: 0 if value else 255)
    delta = ImageChops.difference(result, source)
    if any(ImageChops.multiply(channel, outside).getbbox() for channel in delta.split()):
        raise ValueError("Pixels changed outside mask")
    if not delta.getbbox():
        raise ValueError("Masked edit changed no pixels")
    return result

def crop_edit_inputs(source, mask, size, folder, step):
    """Zoom the edit support to a model-sized canvas, with scene context."""
    with Image.open(mask) as selection:
        left, top, right, bottom = selection.getbbox()
        width, height = size
        context_width = min(width, round((right - left) * 1.25))
        context_height = min(height, round((bottom - top) * 1.25))
        x = max(0, min(width - context_width, (left + right - context_width) // 2))
        y = max(0, min(height - context_height, (top + bottom - context_height) // 2))
        box = (x, y, x + context_width, y + context_height)
        # Use a common scale in both axes to avoid stretching the scene.
        dimensions = ImageOps.contain(selection.crop(box), size).size
        xpad, ypad = (width - dimensions[0]) // 2, (height - dimensions[1]) // 2
        raw_box = (xpad, ypad, xpad + dimensions[0], ypad + dimensions[1])
        mask_input = Image.new("L", size)
        mask_input.paste(selection.crop(box).resize(dimensions, Image.Resampling.BILINEAR), (xpad, ypad))
    # Reflect the edge when adding context along the short axis.
    import numpy as np
    patch = rgb(source).crop(box).resize(dimensions, Image.Resampling.LANCZOS)
    padded = np.pad(np.asarray(patch), ((ypad, size[1] - raw_box[3]), (xpad, size[0] - raw_box[2]), (0, 0)),
                    mode="reflect")
    source_file, mask_file = folder / f"{step}_input.png", folder / f"{step}_input_mask.png"
    save_png(Image.fromarray(padded), source_file)
    save_png(mask_input, mask_file)
    write_json(folder / f"{step}_crop.json", {"source_box": box, "raw_box": raw_box, "resample": "lanczos"})
    return source_file, mask_file, box, raw_box


def case(engine, setup, scene_spec, seed, output, cancelled, deadline):
    name, scene, subject, foreground = scene_spec
    folder = output / engine / name
    folder.mkdir(parents=True, exist_ok=True)
    style = setup.get("style", STYLES[engine])
    scene = f"{style} {scene}"
    scene_with_subject = scene.replace("empty ", "")
    prop = foreground.split(" partly ")[0].split(" covering ")[0].split(" hides ")[0].split(" overlaps ")[0].rstrip(".")
    prompts = {"one_pass": f"{scene_with_subject} {subject} {foreground}", "background": scene,
               "subject_raw": f"{subject} {scene_with_subject}",
               "foreground_raw": f"{prop}. {style}"}
    bounds = {"subject": (0.25, 0.30, 0.75, 0.83), "foreground": (0.37, 0.60, 0.74, 0.85)}
    bounds.update(setup.get("edit_boxes", {}).get(name, {}))
    negative = setup.get("negative_prompts", {}).get(name, {})
    inputs = json.loads(json.dumps({"setup": setup, "seed": seed, "prompts": prompts, "negative_prompts": negative, "bounds": bounds,
                                    "foreground_encoding": "masked"}))
    inputs_file = folder / "inputs.json"
    if inputs_file.is_file() and json.loads(inputs_file.read_text()) != inputs:
        raise ValueError(f"Changed recipe for {folder}; choose a new output folder")
    if not inputs_file.is_file():
        write_json(inputs_file, inputs)
    for name, box in bounds.items():
        mask_path = folder / f"{name}_mask.png"
        if not mask_path.is_file():
            save_png(mask_image(setup["size"], box), mask_path)
    for step, prompt in prompts.items():
        source = mask = None
        if step == "subject_raw":
            source, mask = folder / "background.png", folder / "subject_mask.png"
        elif step == "foreground_raw":
            source, mask = folder / "subject.png", folder / "foreground_mask.png"
        dest = folder / f"{step}.png"
        if not (dest.is_file() and (dest.with_suffix(".json").is_file() or setup.get("crop_edit") and source)):
            graph_source, graph_mask, model_output = source, mask, dest
            if source and setup.get("crop_edit"):
                graph_source, graph_mask, box, raw_box = crop_edit_inputs(source, mask, setup["size"], folder, step)
                model_output = folder / f"{step}_model.png"
            graph = graph_for(engine, setup, seed, prompt, graph_source, graph_mask,
                              replace=step == "foreground_raw", negative=negative.get(step, ""))
            render(graph, model_output, cancelled, deadline)
            if model_output != dest:
                patch = rgb(model_output).crop(raw_box)
                proposal = rgb(source)
                proposal.paste(patch.resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.LANCZOS), box[:2])
                save_png(proposal, dest)
        if source:
            with Image.open(mask) as image:
                result = paste(rgb(source), rgb(dest), image)
            save_png(result, folder / step.replace("_raw", ".png"))
    write_json(folder / "recipe.json", {"schema": "artpipe.own_liked/1", "engine": engine,
                                       "setup": setup, "split": setup.get("split", "develop"), "seed": seed,
                                       "prompts": prompts, "negative_prompts": negative, "outside_changed": [0, 0],
                                       "review": "pending"})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=SETUPS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", help="Verified ComfyUI checkpoint filename for a selected SDXL-family model")
    parser.add_argument("--setup", type=Path, help="Verified recipe overrides for this setup")
    parser.add_argument("--case", help="Render just this scene using its regular seed")
    args = parser.parse_args()
    if not LOCAL:
        parser.error("The fixture renderer requires loopback ComfyUI")
    setup = dict(SETUPS[args.engine])
    if args.setup:
        setup.update(json.loads(args.setup.read_text()))
    setup.setdefault("loras", [])
    setup["hires"] = False
    if args.checkpoint:
        setup["checkpoint"] = args.checkpoint
    if args.engine in {"zimage", "klein", "illustrious", "flux"} and not setup["loras"]:
        parser.error("Supply a verified style adapter in --setup for this recipe")
    if args.engine == "noobai" and "checkpoint" not in setup:
        parser.error("Supply the verified NoobAI checkpoint with --checkpoint")
    scene_data = json.loads(Path(__file__).with_name("cases.json").read_text())
    scenes = [SCENES[index] for index in setup["cases"]] if "cases" in setup else scene_data[args.engine]
    if args.case and not any(row[0] == args.case for row in scenes):
        parser.error(f"Case {args.case} does not belong to {args.engine}")
    def free():
        return api("/system_stats")["devices"][0]["vram_free"] // 2**20
    job = {"model": args.engine, "manifest": "own_liked", "step": args.engine, "resources": {}}
    with gpu(job, 1, free) as (_, _, cancelled, _):
        os.environ["ARTPIPE_BROKER_HELD"] = "1"
        try:
            deadline = time.monotonic() + 42 * 60
            runtime = api("/system_stats")
            dest = args.output / args.engine
            dest.mkdir(parents=True, exist_ok=True)
            fields = ("comfyui_version", "python_version", "pytorch_version", "os")
            write_json(dest / "runtime.json", {
                "system": {key: runtime["system"].get(key) for key in fields},
                "device": {key: runtime["devices"][0].get(key) for key in ("type", "name", "vram_total")},
            })
            offset = list(SETUPS).index(args.engine) * len(scenes)
            for index, scene in enumerate(scenes, offset):
                if args.case is None or scene[0] == args.case:
                    seed = 625110 + index * 531
                    case(args.engine, setup, scene, seed, args.output, cancelled, deadline)
        finally:
            os.environ.pop("ARTPIPE_BROKER_HELD", None)

if __name__ == "__main__":
    main()
