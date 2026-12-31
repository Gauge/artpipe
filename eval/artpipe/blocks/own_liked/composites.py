"""Render and assemble original own_liked fixtures from independently generated assets."""

import argparse
import json
import os
from pathlib import Path
import shutil
import time

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

from build import SETUPS, STYLES, api, gpu, graph_for, render, save_png, write_json
import cutout


STAGES = ("background", "subject_asset", "foreground_asset", "one_pass")
LAYERS = ("contact_shadow", "subject", "foreground")
QUALITY = {
    "pony": "score_9, score_8_up, score_7_up",
    "illustrious": "masterpiece, best quality, very aesthetic, highres, newest",
    "noobai": "masterpiece, best quality, good quality, very aesthetic, highres, newest",
}
SAFE = "nsfw, nudity, child, teenager, cropped feet, extra limbs, deformed hands, watermark, text"


def prompts(engine, setup, scene):
    style = setup.get("style", STYLES[engine])
    quality = ", ".join(part for part in (QUALITY.get(engine), setup.get("trigger")) if part)
    prefix = quality + ", " if quality else ""
    background, subject, foreground, lighting = (scene[name] for name in
                                                ("background", "subject", "foreground", "lighting"))
    studio = scene.get("key", "light gray")
    no_people = "no_humans" if engine in QUALITY else "no people"
    # Keep the same light direction and palette in assets and final scene.
    isolated = f"simple background, solid {studio} background, flat color background, studio light"
    return {
        "background": f"{prefix}{background}, scenery, {no_people}, clear floor, {style}, {lighting}",
        "subject_asset": f"{prefix}{subject}, solo, centered, full body, feet in frame, "
                         f"{isolated}, {style}, {lighting}",
        "foreground_asset": f"{prefix}{foreground}, {no_people}, still life, isolated single object, "
                            f"centered, entire object visible, {isolated}, {style}, {lighting}",
        "one_pass": f"{prefix}{subject}, full body, in {background.replace('empty ', '', 1)}, {lighting}, {style}, "
                    f"{foreground} stands in the near foreground and partially covers the subject's lower body.",
    }


def render_cases(engine, setup, scenes, output, tries, requested_stages=STAGES, drafts=None, broker_home=None):
    def free():
        return api("/system_stats")["devices"][0]["vram_free"] // 2**20

    job = {"model": engine, "manifest": "own_liked_cutouts", "step": engine, "resources": {}}
    with gpu(job, 1, free, home=broker_home) as (_, _, cancelled, _):
        os.environ["ARTPIPE_BROKER_HELD"] = "1"
        try:
            deadline = time.monotonic() + 42 * 60
            stats = api("/system_stats")
            runtime = {key: stats["system"].get(key) for key in ("comfyui_version", "pytorch_version")}
            runtime["device"] = stats["devices"][0].get("name")
            for scene in scenes:
                text = prompts(engine, setup, scene)
                for attempt in tries:
                    seed = scene["seed"] + 1009 * attempt
                    folder = output / engine / scene["id"] / str(attempt)
                    folder.mkdir(parents=True, exist_ok=True)
                    record = folder / "renders.json"
                    previous = json.loads(record.read_text()) if record.is_file() else {}
                    stages = previous.get("stages", {})
                    for offset, stage in enumerate(STAGES):
                        if stage not in requested_stages:
                            continue
                        # The whole scene and subject use the same seed. Offset the empty plate and prop.
                        stage_seed = seed + (1, 0, 2, 0)[offset]
                        negative = SAFE
                        if engine == "pony":
                            negative = "score_4, score_3, score_2, " + negative
                        if stage in {"background", "foreground_asset"}:
                            negative += ", 1girl, 1boy, portrait" if engine in QUALITY else ", people, figures"
                        if stage.endswith("_asset"):
                            negative += ", gradient, cast shadow, silhouette"
                        asset = folder / f"{stage}.png"
                        stage_runtime = stages.get(stage, {}).get("runtime", previous.get("runtime", runtime))
                        stages[stage] = {"seed": stage_seed, "prompt": text[stage], "negative": negative,
                                         "runtime": stage_runtime if asset.is_file() else runtime}
                        init = None
                        if drafts is not None and stage.endswith("_asset"):
                            draft = drafts / scene["id"] / f"{stage}.png"
                            if draft.is_file():
                                init = folder / f"{stage}_draft.png"
                                if not init.exists():
                                    shutil.copyfile(draft, init)
                                stages[stage]["draft"] = init.name
                        graph = graph_for(engine, setup, stage_seed, text[stage], negative=negative, init=init)
                        render(graph, asset, cancelled, deadline)
                    write_json(record, {"engine": engine, "setup": setup, "scene": scene, "seed": seed,
                                        "stages": stages, "runtime": previous.get("runtime", runtime)})
        finally:
            os.environ.pop("ARTPIPE_BROKER_HELD", None)


def place(image, canvas_size, placement):
    """Place a tight, premultiplied-resized cutout using fractional x, baseline and height."""
    alpha = image.getchannel("A")
    bounds = alpha.point(lambda a: 255 if a >= 24 else 0).getbbox()
    if bounds is None:
        raise ValueError("Cutout has no subject")
    left, top, right, bottom = bounds
    w, h = canvas_size
    x, baseline, fraction = placement
    # Retain a small margin beyond the placement bounds for fine, translucent edges.
    padded = max(0, left - 6), max(0, top - 6), min(image.width, right + 6), min(image.height, bottom + 6)
    source = image.crop(padded)
    scale = min(fraction * h / (bottom - top), (w - 8) / (right - left))
    resized = source.resize((max(1, round(source.width * scale)), max(1, round(source.height * scale))),
                            Image.Resampling.LANCZOS)
    ox = round(w * x - ((left + right) / 2 - padded[0]) * scale)
    oy = round(h * baseline - (bottom - padded[1]) * scale)
    canvas = Image.new("RGBA", canvas_size)
    canvas.alpha_composite(resized, (ox, oy))
    return canvas


def shadow(canvas_size, patches, strength, contacts=None):
    """Draw one layer with soft contact shadows under both grounded assets."""
    result = Image.new("RGBA", canvas_size)
    w, h = canvas_size
    if contacts is None:
        contacts = []
        for patch in patches:
            alpha = patch.getchannel("A").point(lambda a: 255 if a >= 96 else 0)
            left, top, right, bottom = alpha.getbbox()
            height = bottom - top
            base = alpha.crop((left, max(top, bottom - round(height * .12)), right, bottom)).getbbox()
            foot_w = base[2] - base[0]
            radius_y = max(2, round(height * .022))
            contacts.append(((left + (base[0] + base[2]) / 2) / w, bottom / h,
                             1.22 * foot_w / w, 2 * radius_y / h, strength))
    for x, y, width, height, opacity in contacts:
        bounds = ((x - width / 2) * w, (y - height / 2) * h,
                  (x + width / 2) * w, (y + height / 2) * h)
        mask = Image.new("L", canvas_size)
        ImageDraw.Draw(mask).ellipse(bounds, fill=opacity)
        tint = Image.new("RGBA", canvas_size, (25, 26, 30, 0))
        tint.putalpha(mask.filter(ImageFilter.GaussianBlur(max(2, round(height * h * .27)))))
        result = Image.alpha_composite(result, tint)
    return result


def _rgba(path):
    with Image.open(path) as image:
        return image.convert("RGBA")


def alpha_sum(mask):
    return sum(value * count for value, count in enumerate(mask.histogram()))


def grade(image, gain, lift, saturation=1.0, remove_magenta=False):
    """Match the foreground's light and palette while retaining its exact alpha."""
    bands = [band.point([max(0, min(255, round(value * scale + offset))) for value in range(256)])
             for band, scale, offset in zip(image.split()[:3], gain, lift)]
    if remove_magenta:
        red, green, blue = bands
        spill = ImageChops.subtract(ImageChops.darker(red, blue), green)
        bands = [ImageChops.subtract(red, spill), green, ImageChops.subtract(blue, spill)]
    color = ImageEnhance.Color(Image.merge("RGB", bands)).enhance(saturation)
    color.putalpha(image.getchannel("A"))
    return color


def assemble(folder, layout, matte_engine, device):
    info = json.loads((folder / "renders.json").read_text())
    patches = []
    plate = _rgba(folder / "background.png")
    mattes = {name: folder / f"{name}_matte_{matte_engine}" for name in ("subject", "foreground")}
    missing = [{"input": str(folder / f"{name}_asset.png"),
                "out_cutout": str(matte / "cutout.png"),
                "out_mask": str(matte / "mask.png"),
                "out_json": str(matte / "cutout.json"), "despill": True}
               for name, matte in mattes.items() if not (matte / "cutout.json").is_file()]
    if missing:
        cutout.extract_batch(missing, engine=matte_engine, device=device)
    for name, matte in mattes.items():
        patch = _rgba(matte / "cutout.png")
        if name in layout.get("erase", {}):
            keep = Image.new("L", patch.size, 255)
            for polygon in layout["erase"][name]:
                ImageDraw.Draw(keep).polygon([tuple(point) for point in polygon], fill=0)
            patch.putalpha(ImageChops.multiply(patch.getchannel("A"), keep))
        if name in layout.get("color", {}):
            patch = grade(patch, **layout["color"][name])
        if name in layout.get("rotation", {}):
            patch = patch.rotate(layout["rotation"][name], Image.Resampling.BICUBIC, expand=True)
        patches.append(place(patch, plate.size, layout[name]))
    subject, foreground = patches
    subject_alpha, front_alpha = [item.getchannel("A") for item in patches]
    bounds = subject_alpha.point(lambda a: 255 if a >= 24 else 0).getbbox()
    fraction = (bounds[3] - bounds[1]) / plate.height
    overlap = alpha_sum(ImageChops.multiply(subject_alpha, front_alpha)) / alpha_sum(subject_alpha)
    if not 0.40 <= fraction <= 0.80 or not 0.025 <= overlap <= 0.45:
        raise ValueError(f"{folder}: subject height {fraction:.1%}, occluded subject area {overlap:.1%}")
    contact = shadow(plate.size, patches, layout.get("shadow", 115), layout.get("contacts"))
    for name, overlay in zip(LAYERS, (contact, *patches)):
        save_png(plate.convert("RGB"), folder / f"under_{name}.png")
        save_png(overlay, folder / f"{name}_layer.png")
        mask = overlay.getchannel("A")
        save_png(mask, folder / f"{name}_mask.png")
        composed = Image.alpha_composite(plate, overlay)
        outside = mask.point(lambda a: 0 if a else 255)
        if any(ImageChops.multiply(c, outside).getbbox()
               for c in ImageChops.difference(plate.convert("RGB"), composed.convert("RGB")).split()):
            raise ValueError(f"{name} changed pixels outside its mask")
        plate = composed
    save_png(plate.convert("RGB"), folder / "composite.png")
    recipe = {**info, "schema": "artpipe.own_liked/2", "split": info["setup"].get("split", "develop"),
              "matte_engine": matte_engine, "layout": layout, "subject_height": round(fraction, 5),
              "subject_occlusion": round(overlap, 5), "review": "pending"}
    write_json(folder / "recipe.json", recipe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    generate = subs.add_parser("render")
    generate.add_argument("engine", choices=SETUPS)
    generate.add_argument("--setups", type=Path, required=True)
    generate.add_argument("--scenes", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--case", action="append")
    generate.add_argument("--attempt", type=int, action="append")
    generate.add_argument("--stage", choices=STAGES, action="append",
                          help="Render only these assets when trying another seed")
    generate.add_argument("--drafts", type=Path, help="Optional original sketches for isolated asset renders")
    generate.add_argument("--broker-home", type=Path, help="Shared Artpipe runtime that owns the GPU queue")
    compose = subs.add_parser("assemble")
    compose.add_argument("folder", type=Path)
    compose.add_argument("--layout", type=Path)
    compose.add_argument("--matte", choices=cutout.ENGINE_NAMES, default="flat")
    compose.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "render":
        setups = json.loads(args.setups.read_text())
        setup = {"loras": [], **SETUPS[args.engine], **setups[args.engine]}
        scenes = json.loads(args.scenes.read_text())[args.engine]
        chosen = scenes if args.case is None else [row for row in scenes if row["id"] in args.case]
        if not chosen or args.case and len(chosen) != len(set(args.case)):
            parser.error("Unknown scene for this setup")
        render_cases(args.engine, setup, chosen, args.output, args.attempt or [0],
                     args.stage or STAGES, args.drafts, args.broker_home)
        return
    info = json.loads((args.folder / "renders.json").read_text())
    layout = json.loads(args.layout.read_text()) if args.layout else info["scene"]["layout"]
    assemble(args.folder, layout, args.matte, args.device)


if __name__ == "__main__":
    main()
