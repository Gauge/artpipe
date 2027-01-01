"""Regenerate the editable ComfyUI templates from the Artpipe graph builders.

Run with Artpipe's Python, passing eval/artpipe/fixtures/comfy_template_schema.json.
After a ComfyUI pin change, pass the new /object_info JSON and use --write-schema
to refresh the offline schema fixture.
"""
import argparse
import json
from pathlib import Path, PurePosixPath
import sys

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "comfyui_nodes/Artpipe/example_workflows"
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import choice
import comfy_graphs
import comfy_layout
import comfy_workflows
from cutout import comfy_mask
import flow
import repaint
from visual import Graph

SUBJECT = ("An editorial still-life photograph of a single deep cobalt-blue glazed ceramic mug on a honey oak table. "
           "The mug is slightly left of center with its handle pointing left. A whole yellow lemon sits separately to its right, "
           "with a folded ivory linen napkin behind the lemon. Warm window light from the upper left gives the glaze a gentle "
           "reflection and shows the wood grain. A plain warm cream wall, a calm composition, no text.")
FRAMING = " All three objects sit fully within the frame with generous space around them."
INPUT = comfy_workflows.SAMPLE
DRAFT_SIZE = [832, 1216]
SAMPLE_SIZE = [512, 752]
BLEND = 0.32                # share of a Stable Diffusion XL pass laid over the plain enlargement, which keeps fine marks
SAMPLE_MEGAPIXELS = 0.37    # gives SAMPLE_SIZE for the example picture
COLORS = ("#355b74", "#32695a", "#775733", "#72536f")
# ComfyUI writes a stage title in the colour of its group, so these are lighter than the notes.
GROUP_COLORS = ("#6fb1dc", "#5fc3a5", "#d99a5b", "#c78fc2")
SAVE = "SaveImage"
IMAGE_SAVERS = (SAVE, "SaveImageAdvanced")
IMAGE_LOADERS = {"ArtpipeLoadImage", "ArtpipeLoadPaintedImage"}


def link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and type(value[1]) is int


class Workflow:
    def __init__(self, name, intro, commands):
        self.name = name
        self.intro = intro
        self.commands = commands
        self.graph = Graph()
        self.groups = []
        self.titles = {}

    def stage(self, title, note, *, bypass=False):
        self.groups.append((title, note, len(self.graph.data) + 1, bypass))

    def load(self, image, *, painted=False):
        source = self.graph("ArtpipeLoadPaintedImage" if painted else "ArtpipeLoadImage", image=image)
        self.titles[source[0]] = "Load Image"
        return source

    def save(self, image, take, *, title=None, png16=False):
        prefix = f"artpipe/{self.name}/{take}"
        if png16:
            result = self.graph("SaveImageAdvanced", images=image, filename_prefix=prefix,
                                **{"format": "png", "format.bit_depth": "16-bit",
                                   "format.input_color_space": "sRGB", "format.channels": "auto"})
        else:
            result = self.graph(SAVE, images=image, filename_prefix=prefix)
        self.titles[result[0]] = title or take.capitalize()
        return image

    def merge(self, graph, *, replace=None, share=False):
        """Append a production graph, connecting placeholders to actual upstream sockets."""
        saves = [key for key, node in graph.items() if node["class_type"] == SAVE]
        if saves != [next(reversed(graph), None)]:
            raise ValueError("Expected a graph with one final Save Image")
        # Nodes that lead nowhere would only puzzle whoever opens the graph.
        needed = set(saves)
        for key in reversed(graph):
            if key in needed:
                needed.update(value[0] for value in graph[key]["inputs"].values() if link(value))
        g = self.graph
        edges = {}
        for key, node in graph.items():
            if key not in needed:
                continue
            op, raw = node["class_type"], node["inputs"]
            if op == SAVE:
                result = edges[raw["images"][0]]
                return [result[0], raw["images"][1] + result[1]]
            if replace and (output := replace(op, raw)) is not None:
                edges[key] = output
                continue
            inputs = {name: [edges[value[0]][0], edges[value[0]][1] + value[1]] if link(value) else value
                      for name, value in raw.items()}
            reusable = share and op in {"CheckpointLoaderSimple", "UNETLoader", "CLIPLoader", "VAELoader",
                                        "CLIPTextEncode", "ModelSamplingAuraFlow", "ConditioningZeroOut",
                                        "ImageScale", "ImageScaleBy", "VAEEncode"}
            existing = next((n for n, config in g.data.items()
                             if config == {"class_type": op, "inputs": inputs}), None) if reusable else None
            edges[key] = [existing, 0] if existing else g(op, **inputs)
        raise ValueError("Expected a graph ending in Save Image")


DRAFTS = {
    "klein": "Klein",
    "zimage": "Z-Image",
    "sdxl": "Stable Diffusion XL",
}


def draft_step(family):
    seed = {"klein": 29, "sdxl": 29, "zimage": 17}[family]
    step = {"kind": "image", "prompt": SUBJECT + (FRAMING if seed != 17 else ""), "size": DRAFT_SIZE, "seed": seed}
    return {**step, **choice.middle("image", {"engine": family}, size=False)}


def interval(goal, key):
    """Public workflow range and its starting value."""
    low, middle, high, _ = flow.public()["stages"][goal][key]
    return (low, high), middle


def words(span):
    return f"{span[0]:g} to {span[1]:g}"


def larger(g, image, scale):
    """A resize by a factor keeps the proportions of whatever picture arrives."""
    return g("ImageScaleBy", image=image, upscale_method="lanczos", scale_by=scale)


def swap_resize(graph, op, **settings):
    """Replace the fixed-size resizes of a production graph with proportional ones."""
    keys = [key for key, node in graph.items() if node["class_type"] == "ImageScale"]
    for key in keys:
        graph[key] = {"class_type": op, "inputs": {"image": graph[key]["inputs"]["image"], "upscale_method": "lanczos", **settings}}
    return keys


def follow_size(graph, megapixels):
    """Scale the picture to an area and let the latent and the scheduler take its size."""
    resized, = swap_resize(graph, "ArtpipeScaleEditImage", megapixels=megapixels, resolution_steps=16)
    result = {}
    for key, node in graph.items():
        result[key] = node
        if key == resized:
            result["size"] = {"class_type": "GetImageSize", "inputs": {"image": [resized, 0]}}
        elif node["class_type"] in ("EmptyFlux2LatentImage", "Flux2Scheduler"):
            node["inputs"].update(width=["size", 0], height=["size", 1])
    return result


def refinement(w, family, settings, image, size, *, scale=1, blend=None):
    if family == "klein":
        # The reference holds the contents, while denoising starts from the
        # resized image rather than generating from a blank latent.
        graph = comfy_graphs.build(dict(settings, kind="edit", input="@pass", size=size))
        swap_resize(graph, "ImageScaleBy", scale_by=scale)
        return w.merge(graph, share=True, replace=lambda op, raw: image if op == "LoadImage" else None)
    resized = larger(w.graph, image, scale)
    result = w.merge(repaint.repair_graph(settings, Path(".")), share=True,
                     replace=lambda op, raw: resized if op == "LoadImage" else None)
    if blend is not None:
        return w.graph("ImageBlend", image1=resized, image2=result, blend_factor=blend, blend_mode="normal")
    return result


def generation(family, *, repair_family=None):
    title = DRAFTS[family]
    draft = draft_step(family)
    repair_family = repair_family or family
    w = Workflow(comfy_workflows.DRAFT_NAMES[family], f"# Generate with {title}\n\n"
                 "Describe the picture you want in **Prompt** and press **Run** to save a draft. "
                 + ("The later stage is switched off. When you like the draft, click **Save larger pass**, press Ctrl+B and run again."
                    if family == "sdxl" else
                    "The two later stages are switched off. When you like the draft, click **Save larger pass**, press Ctrl+B and "
                    "run again. Do the same with **Save detail**."),
                 [f"./art install image --model {family}"]
                 + ([f"./art install img2img --model {repair_family}"] if repair_family != "klein" else []))
    liked = choice.liked(draft, family)
    w.stage("Draft", f"Set the words and look at the composition before going on. "
            f"Try {liked['steps'].split(',')[0]} steps. Fix the seed to compare changes.")
    first = w.merge(comfy_graphs.build(draft))
    w.save(first, "draft", title="Save draft")
    levels, steps = interval("second_pass", "steps")
    strengths, denoise = interval("second_pass", "denoise")
    scales, scale = interval("second_pass", "scale")
    w.stage("Second pass", f"Enable Save larger pass after you like the draft. Try {words(scales)} times the source size, "
            f"{words(levels)} steps and denoise {words(strengths)}. "
            + ("A lower blend keeps more of the draft." if family == "sdxl" else "Lower denoise holds the composition."), bypass=True)
    second = dict(draft, engine=repair_family, kind="img2img", denoise=denoise, steps=int(steps))
    if repair_family != family:
        second.update(choice.middle("image", {"engine": repair_family}, size=False), steps=int(steps))
    large = [round(side * scale / 16) * 16 for side in draft["size"]]
    finish = refinement(w, repair_family, second, first, large, scale=scale, blend=BLEND if family == "sdxl" else None)
    w.save(finish, "larger", title="Save larger pass")
    if family == "sdxl":
        # A detail pass at 512 and 1024 pixels lost glaze and cloth texture in every trial.
        return w

    levels, steps = interval("detail", "steps")
    strengths, denoise = interval("detail", "denoise")
    w.stage("Local detail", "Position the crop around the lemon and describe its peel. "
            f"Try {words(levels)} steps and denoise {words(strengths)}. Enable Save detail with Ctrl+B. "
            "Compare the result with the larger pass and keep the better one.", bypass=True)
    fine = dict(second, steps=int(steps), denoise=denoise,
                prompt="Close-up photograph. A yellow lemon with fine natural dimples on its peel. "
                       "Keep the original edge, colour, light and position.")
    add_local(w, repair_family, fine, finish, large, family)
    return w


def edit_step(source, *, masked=False):
    words = ("Change the yellow lemon to a vivid green lime of the same shape and size. Keep the lighting and everything around it."
             if masked else "Change the blue mug to glossy coral-red ceramic. Keep its shape, the lemon, the napkin and the lighting.")
    step = {"kind": "edit", "input": str(source), "prompt": words, "seed": 17,
            "crop_context": None, "engine": "klein", "steps": 4, "sampler": "euler", "scheduler": "flux2"}
    if masked:
        step["mask"] = "selection.png"
    return step


def change(masked):
    name = comfy_workflows.PAINTED if masked else comfy_workflows.WHOLE
    headline = "Change a painted area" if masked else "Change the whole picture by words"
    w = Workflow(name, f"# {headline}\n\n"
                 "Press **Run** to try the example, or choose your own picture in **Load Image**. "
                 "Say in **Prompt** what should change.", ["./art install edit"])
    w.stage("Picture", "Choose an opaque picture, right-click Load Image, open the mask editor, paint over the area to change and save the mask. "
            "For 16-bit art, choose the unpainted file in original and the mask editor's saved PNG in image to keep the original colors. "
            "Without paint the picture stays as it is." if masked else
            "Choose a picture. The next stage scales it and keeps its proportions.")
    step = {**edit_step("@sample", masked=masked), "size": SAMPLE_SIZE}
    graph = follow_size(comfy_graphs.build(step), SAMPLE_MEGAPIXELS)
    source = w.load(comfy_workflows.MASKED_SAMPLE if masked else INPUT, painted=masked)
    # The file used for painting a mask is also the reference image.
    # The Artpipe masked-edit graph makes a complete draft before the paste.
    w.stage("Generate the change", f"Describe one visible change in Prompt. Try {step['steps']} steps. Fix the seed while comparing the words. "
            "Use batch size to choose among several results. Megapixels sets the working size: 1 is about 1024 by 1024 pixels. "
            "If the short edge rounds to zero, increase megapixels or pad the short edge of the input image.")
    image = w.merge(graph, replace=lambda op, raw: source if op == "LoadImage" else None)
    if masked:
        w.stage("Keep the rest", "Compare the edge of the painted area with the original. Only that area receives new pixels.")
        size = w.graph("GetImageSize", image=image)
        originals = w.graph("RepeatImageBatch", image=source, amount=[size[0], 2])
        image = w.graph("ImageCompositeMasked", destination=originals, source=image, mask=[source[0], 1],
                        x=0, y=0, resize_source=True)
    w.save(image, "change", title="Save changed picture", png16=masked)
    return w


def named_cut_graph():
    graph = json.loads((ROOT / comfy_workflows.NAMED_GRAPH).read_text(encoding="utf-8"))
    graph["2"]["inputs"]["image"] = INPUT
    graph["3"]["inputs"]["text"] = "cup"
    graph["6"]["inputs"]["images"] = graph.pop("5")["inputs"]["mask"]
    return graph


def cutout(named):
    name = comfy_workflows.NAMED if named else comfy_workflows.FOREGROUND
    title = "Cut out by name" if named else "Cut out what stands in front"
    component = "sam3" if named else "birefnet"
    start = ("Choose a picture in **Load Image**, name the object in **Prompt** and press **Run**." if named else
             "Choose a picture in **Load Image** and press **Run**.")
    w = Workflow(name, f"# {title}\n\n{start} Compare the two previews before using the transparent file.",
                 [f"./art install --component {component}"])
    if named:
        note = ("Use a short name for a visible object. Try a threshold of 0.5 to 0.75 and 0 to 5 refinement iterations. "
                "Lower the threshold if it misses the object.")
    else:
        note = "Choose the picture and check thin edges. Try a working resolution of 768 to 1024 pixels."
    w.stage("Find the subject", note)
    g = w.graph
    source = w.load(INPUT)
    if named:
        mask = w.merge(named_cut_graph(), replace=lambda op, raw: source if op == "LoadImage" else None)
    else:
        mask = comfy_mask(g, source)
    w.stage("Save and check the edge", "Save the transparent picture. Inspect the magenta and dark previews for holes and halos.")
    input_alpha = g("InvertMask", mask=[source[0], 1])
    mask = g("MaskComposite", destination=mask, source=input_alpha, x=0, y=0, operation="multiply")
    transparent = g("JoinImageWithAlpha", image=source, alpha=g("InvertMask", mask=mask))
    w.save(transparent, "transparent", title="Save transparent")
    dims = g("GetImageSize", image=source)
    for name, color in (("Magenta check", 0xff00ff), ("Dark check", 0x181818)):
        bg = g("EmptyImage", width=dims, height=[dims[0], 1], batch_size=1, color=color)
        composite = g("ImageCompositeMasked", destination=bg, source=source, mask=mask, x=0, y=0, resize_source=False)
        preview = g("PreviewImage", images=composite)
        w.titles[preview[0]] = name
    return w


def enlarge():
    w = Workflow(comfy_workflows.ENLARGE, "# Make a picture larger and finer\n\n"
                 "Resize a picture and keep the composition while generating finer texture with Stable Diffusion XL. "
                 "Choose yours in **Load Image**, name its materials in **Prompt** and press **Run**. "
                 "Compare it with the original at full size.", ["./art install img2img --model sdxl"])
    scales, scale = interval("enlarge", "scale")
    w.stage("Enlarge", f"Choose the source picture. Set scale_by to {words(scales)} times the source size.")
    result = larger(w.graph, w.load(INPUT), scale)
    strengths, denoise = interval("enlarge", "denoise")
    levels, steps = interval("enlarge", "steps")
    w.stage("Refine and save", f"Try {words(levels)} steps and denoise {words(strengths)}. "
            "Describe the texture you want to keep. A higher blend_factor takes more from the generated picture: "
            "it cleans up noise and can smooth fine marks such as the pores of a peel.")
    repair = dict(draft_step("sdxl"), kind="img2img", steps=int(steps), denoise=denoise,
                  prompt="A close photograph with fine natural texture: a yellow lemon with small dimples and pores in its peel, "
                         "a blue glazed ceramic mug, a woven linen napkin, a wooden tabletop with visible grain.")
    output = w.merge(repaint.repair_graph(repair, Path(".")),
                     replace=lambda op, raw: result if op == "LoadImage" else None)
    output = w.graph("ImageBlend", image1=result, image2=output, blend_factor=BLEND, blend_mode="normal")
    w.save(output, "larger", title="Save larger picture")
    return w


def add_local(w, family, step, source, size, draft_family):
    g = w.graph
    width, _ = size
    # Use a generous crop for context, then feather the crop into the source.
    # The untouched pixels never go through the repair's latent.
    side = 512
    x = g("PrimitiveInt", value=width - side)
    y = g("PrimitiveInt", value={"klein": 768, "zimage": 992}[draft_family])
    w.titles[x[0]], w.titles[y[0]] = "Crop left", "Crop top"
    patch = g("ImageCrop", image=source, x=x, y=y, width=side, height=side)
    w.titles[patch[0]] = "Crop detail"
    output = refinement(w, family, step, patch, [side, side])
    mask = g("SolidMask", value=1.0, width=side, height=side)
    feather = g("FeatherMask", mask=mask, left=144, top=120, right=48, bottom=144)
    joined = g("ImageCompositeMasked", destination=source, source=output, mask=feather,
               x=x, y=y, resize_source=False)
    w.save(joined, "detail", title="Save detail")


WIDGETS = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLOR"}


def schema_fields(schema, values=None, prefix=""):
    values = {} if values is None else values
    for section in ("required", "optional"):
        fields = schema["input"].get(section, {})
        for name in schema["input_order"].get(section, fields):
            kind, *settings = fields[name]
            options = (settings[0] or {}) if settings else {}
            field = prefix + name
            if kind == "COMFY_DYNAMICCOMBO_V3":
                choices = options["options"]
                yield field, "COMBO", {"default": choices[0]["key"]}
                choice = values.get(field, choices[0]["key"])
                branch = next(row["inputs"] for row in choices if row["key"] == choice)
                yield from schema_fields({"input": branch, "input_order": {}}, values, field + ".")
                continue
            if isinstance(kind, list):
                options = {**options, "default": options.get("default", next(iter(kind), None))}
                kind = "COMBO"
            yield field, kind, options


def model_sources():
    """Where every pinned model file belongs and comes from."""
    import model_registry

    rows = {}
    for row in model_registry.load_locks(ROOT / "workflows/artpipe"):
        path = PurePosixPath(row.get("path", ""))
        source = row.get("url") or row.get("source") or ""
        if path.suffix == ".safetensors" and source.startswith("https://huggingface.co/"):
            rows.setdefault(path.name, (path.parent.name, "/".join(source.split("/")[3:5]), source.rsplit("/", 1)[-1]))
    return rows


def introduction(workflow, files):
    """What the first note says: how to start, how to install, and where each model file comes from."""
    sources = model_sources()
    lines = [workflow.intro, "**Install the models from the Artpipe folder**",
             *(f"`{command}`" for command in workflow.commands),
             "On Windows, type `.\\art` in place of `./art`.",
             "**Model files.** The command puts them in place. For a ComfyUI of your own, download them into these folders of `ComfyUI/models`:"]
    rows = []
    for name in files:
        folder, page, original = sources[name]
        # Segment Anything 3 loads as a checkpoint. Artpipe keeps it in a folder of its own.
        folder = "checkpoints" if name == "sam3.safetensors" else folder
        rename = f", where it is called `{original}`" if original.endswith(".safetensors") and original != name else ""
        rows.append(f"- `{name}` in `{folder}` from [{page}](https://huggingface.co/{page}){rename}")
    return "\n\n".join([*lines, "\n".join(rows)])


def document(workflow, catalog):
    graph = workflow.graph.data
    notes, nodes, links, groups = [], [], [], []
    output_nodes = {}
    marks = [*workflow.groups, (None, None, len(graph) + 1, False)]
    for (title, note, start, bypass), (_, _, end, _) in zip(marks, marks[1:]):
        for i in range(start, end):
            entry = graph[str(i)]
            op, values = entry["class_type"], entry["inputs"]
            schema = catalog[op]
            inputs, outputs, widgets = [], [], []
            fields = list(schema_fields(schema, values))
            for name, kind, options in fields:
                value = values.get(name)
                if kind in WIDGETS and not options.get("forceInput"):
                    widgets.append(options.get("default") if link(value) or name not in values else value)
                    if options.get("control_after_generate"):
                        widgets.append("fixed")
                    if not link(value):
                        continue
                edge = None
                if link(value):
                    source, port = int(value[0]), value[1]
                    edge = len(links) + 1
                    origin = output_nodes[source][port]
                    origin["links"].append(edge)
                    links.append([edge, source, port, i, len(inputs), origin["type"]])
                socket = {"name": name, "type": kind, "link": edge}
                if kind in WIDGETS and not options.get("forceInput"):
                    socket["widget"] = {"name": name}
                inputs.append(socket)
            # The page puts the upload button behind every other field.
            widgets.extend("image" for _, _, options in fields if options.get("image_upload"))
            for port, (kind, name) in enumerate(zip(schema["output"], schema["output_name"])):
                outputs.append({"name": name, "type": kind, "slot_index": port, "links": []})
            output_nodes[i] = outputs
            multiline = any(options.get("multiline") for _, _, options in fields)
            height = max(36, max(len(inputs), len(outputs)) * 20 + len(widgets) * 23 + 22)
            height += 64 if multiline else 220 if op in IMAGE_LOADERS else 190 if op in (*IMAGE_SAVERS, "PreviewImage") else 0
            node = dict(id=i, type=op, pos=[0, 0], size=[comfy_layout.WIDTH, height],
                        flags={}, order=i, mode=4 if bypass and op == SAVE else 0, inputs=inputs, outputs=outputs,
                        properties={"Node name for S&R": op}, widgets_values=widgets)
            if op == "CLIPTextEncode":
                node["title"] = "Prompt" if values["text"] else "Negative prompt"
            if str(i) in workflow.titles:
                node["title"] = workflow.titles[str(i)]
            nodes.append(node)
        color = COLORS[len(groups) % len(COLORS)]
        groups.append(dict(id=len(groups) + 1, title=title, members=range(start, end),
                           color=GROUP_COLORS[len(groups) % len(GROUP_COLORS)], font_size=28, flags={}))
        notes.append(("Note", f"How to use this stage: {title}", note, color))
    files = sorted({value for entry in graph.values() for key, value in entry["inputs"].items()
                    if key in {*comfy_graphs.MODEL_FIELDS, "name"} and isinstance(value, str)
                    and value.endswith(".safetensors")})
    notes.insert(0, ("MarkdownNote", "Start here", introduction(workflow, files), COLORS[0]))
    note_ids = []
    for op, title, text, color in notes:
        i = len(nodes) + 1
        note_ids.append(i)
        nodes.append(dict(id=i, type=op, title=title, pos=[0, 0], size=comfy_layout.note_size(text, markdown=op == "MarkdownNote"),
                          flags={}, order=i, mode=0, inputs=[], outputs=[], properties={}, widgets_values=[text],
                          color=color, bgcolor="#252a2d"))
    comfy_layout.place(nodes, links, groups, note_ids)
    reroutes, extensions = comfy_layout.routed_links(nodes, links, groups)
    return dict(last_node_id=len(nodes), last_link_id=len(links), nodes=nodes, links=links, groups=groups,
                config={}, extra={"ds": {"scale": 0.6, "offset": [145, 135]},
                                  "reroutes": reroutes, "linkExtensions": extensions}, version=0.4)


def prompt_from_template(document, catalog):
    """Translate saved widgets and wires for the headless smoke tests."""
    edges = {edge: [str(source), port] for edge, source, port, *_ in document["links"]}
    graph = {}
    for node in document["nodes"]:
        if node["type"] in ("Note", "MarkdownNote") or node["mode"] == 4:
            continue
        values = iter(node["widgets_values"])
        inputs = {}
        for name, kind, options in schema_fields(catalog[node["type"]], inputs):
            if kind in WIDGETS and not options.get("forceInput"):
                value = next(values)
                if value is not None:
                    inputs[name] = value
                if options.get("control_after_generate"):
                    next(values)
        for socket in node["inputs"]:
            if socket["link"] is not None:
                inputs[socket["name"]] = edges[socket["link"]]
        graph[str(node["id"])] = {"class_type": node["type"], "inputs": inputs}
    return graph


def fixture_catalog(catalog, workflows):
    """Keep the socket types and widget metadata needed to regenerate offline."""
    types = sorted({node["class_type"] for workflow in workflows for node in workflow.graph.data.values()})
    result = {}
    for op in types:
        schema = catalog[op]
        result[op] = {key: schema[key] for key in ("display_name", "output", "output_name", "python_module")}
        inputs = result[op]["input"] = {}
        for section in ("required", "optional"):
            fields = schema["input"].get(section, {})
            for name in schema["input_order"].get(section, fields):
                kind, *settings = fields[name]
                options = (settings[0] or {}) if settings else {}
                keep = {key: options[key] for key in
                        ("default", "forceInput", "control_after_generate", "image_upload", "multiline") if key in options}
                if kind == "COMFY_DYNAMICCOMBO_V3":
                    keep["options"] = options["options"]
                if isinstance(kind, list):
                    kind = ["default"] if name == "device" else []
                inputs.setdefault(section, {})[name] = [kind, keep]
        result[op]["input_order"] = {section: list(fields) for section, fields in inputs.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--only", choices=DRAFTS)
    parser.add_argument("--write-schema", type=Path, help="record the pinned node schema for offline tests")
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    workflows = [generation(args.only)] if args.only else all_workflows()
    if args.write_schema:
        schema = fixture_catalog(catalog, workflows)
        rows = [f"  {json.dumps(key)}: {json.dumps(row, ensure_ascii=False)}" for key, row in schema.items()]
        args.write_schema.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8")
    for workflow in workflows:
        target = PACK / f"{workflow.name}.json"
        target.write_text(json.dumps(document(workflow, catalog), indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")


def all_workflows():
    return [*(generation(family) for family in DRAFTS), change(False), change(True),
            cutout(False), cutout(True), enlarge()]


if __name__ == "__main__":
    main()
