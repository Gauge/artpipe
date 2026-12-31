"""The simple screens in ComfyUI: a person fills in a few fields, and the job is the one `./art` would run.

A node of the pack `comfyui_nodes/Artpipe` cannot call `./art run` and wait, because that prompt would queue behind the node itself.
So the work has two halves, and each is one short command that the node starts:

`page`  turns the fields into an ordinary job, builds the graphs of its steps with the production builders and returns them as one graph.
        The node hands that graph back to ComfyUI, which runs it within the same prompt.
`keep`  runs the ordinary job over the pictures that are there now: run folder, record, checks and finishing as always. A step whose
        graph differs from the one the page ran stops the job, since a second prompt would wait for ever.

Neither half may use the card or a lease: the prompt that waits for them holds the server.

ComfyUI tells its own output and temporary folder with each request, since a person may have moved them. Between the halves the graphs and the
record of the page lie under `PAGES`; `keep` moves them into the run, and leaves only the finished pictures in ComfyUI's output folder.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import time
import traceback
from types import SimpleNamespace

import art_config
from paths import code_root, contained, publish_new, runtime_home

DATA = Path("comfyui_nodes/Artpipe/choices.json")
FIND = "workflows/artpipe/graphs/find-by-words.api.json"
PAGES = "data/artpipe/jobs/inputs/pages"      # a place that every checkout shares with its installation
PAGE = re.compile(r"page-[0-9a-f]{12}")
CHANGE_RUN = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}")
SAVE = "ArtpipeSavePicture"     # stands in for SaveImage and writes the graph of the step into the file, not that of the page
DONE = "ArtpipePageDone"
EACH = 8                        # of one named thing, at most this many are found
# Files in example_workflows, in the order a person needs them. ComfyUI opens a screen by address only when its name has no spaces.
SCREENS = ("Generate-pictures", "Change-a-picture", "Cut-out")


class Plain(ValueError):
    """Something the person at the page can mend. The text is all they need; `details` go to the log."""

    def __init__(self, text, details=""):
        super().__init__(text)
        self.details = details


def links(port=8188, host="127.0.0.1"):
    """The address of each screen, by the name a person reads."""
    return {name.replace("-", " "): f"http://{host}:{port}/?template={name}&source=Artpipe&mode=linear" for name in SCREENS}


def choices():
    return json.loads((code_root / DATA).read_text(encoding="utf-8"))


# From the fields to an ordinary job

def generate_job(fields):
    import choice

    data = choices()
    words = str(fields.get("words") or "").strip()
    if not words:
        raise Plain("Write a few words about the picture first.")
    if fields["kind"] not in data["kinds"] or fields["shape"] not in data["shapes"]:
        raise Plain("This kind or shape is not on the list any more. Open the screen again from the templates.")
    kind, count = data["kinds"][fields["kind"]], int(fields["how_many"])
    if not 1 <= count <= data["most"]:
        raise Plain(f"Choose between 1 and {data['most']} pictures.")
    if words[-1].isalnum():
        words += "."        # the kind of picture follows as a sentence of its own
    brief = {"goal": "image", "id": "picture", "prompt": words, "seed": int(fields["number"]),
             **choice.middle("image", {"engine": kind["engine"]}, size=False), "style": kind["style"], "size": data["shapes"][fields["shape"]]}
    behind = data["behind"].get(fields.get("behind", next(iter(data["behind"]))))
    if behind is None:
        raise Plain("This choice behind the picture is not on the list any more. Open the screen again from the templates.")
    brief["style"] = " ".join(filter(None, (brief["style"], behind.get("words"))))
    brief.update(behind.get("fields", {}))
    return {**brief, "variants": count} if count > 1 else brief


def change_job(fields):
    words = " ".join(str(fields.get("words") or "").split())
    if not words:
        raise Plain("Write what to change in the picture first.")
    data = choices()
    count = int(fields["how_many"])
    if not 1 <= count <= data["most"]:
        raise Plain(f"Choose between 1 and {data['most']} pictures.")
    if words[-1].isalnum():
        words += "."
    brief = {"goal": "edit", "id": "change", "input": fields["picture"], "prompt": f"{words} {data['change']['words']}",
             "seed": int(fields["number"]), "keep_unchanged": True, "operation": "edit", **data["change"]["fields"]}
    return {**brief, "variants": count} if count > 1 else brief


def cutout_job(fields):
    names = [part.strip() for part in re.split(r"[,\n]", str(fields.get("what") or "")) if part.strip()]
    if not names:
        return {"goal": "cutout", "id": "cutout", "input": fields["picture"], "engine": "birefnet"}
    names = list(dict.fromkeys(" ".join(re.sub("[:()]", " ", name).split()) for name in names))

    def find(key, *wanted):
        return {"id": key, "kind": "comfygraph", "graph": FIND, "files": [fields["picture"]],
                "set": {"2.image": {"file": 0}, "3.text": ", ".join(f"{name}:{EACH}" for name in wanted)}, "save": {"mask.png": "6"}}

    # One mask for all is cut. The masks of the single names only tell which of them was not there.
    return {"steps": [
        find("find", *names), *(find(f"name-{n}", name) for n, name in enumerate(names, 1) if len(names) > 1),
        {"id": "cutout", "kind": "layeredge", "input": fields["picture"], "mask": "@find/mask.png"},
    ]}


JOBS = {"generate": generate_job, "cutout": cutout_job, "change": change_job}


# From the job to one graph

def merge(graphs, page, prefix=""):
    """One graph from the graphs of all steps. Equal nodes, above all the loaders, are there once; each SaveImage becomes ours."""
    merged, seen, saves = {}, {}, []
    for step, graph in graphs.items():
        names = {}

        def add(key):
            if key in names:
                return names[key]
            node = graph[key]
            inputs = {field: [add(str(value[0])), value[1]] if _link(value, graph) else value for field, value in node["inputs"].items()}
            node = {"class_type": node["class_type"], "inputs": inputs}
            if node["class_type"] == "SaveImage":
                node = {"class_type": SAVE, "inputs": {**inputs, "recipe": json.dumps(graph)}}
            same = json.dumps(node, sort_keys=True)
            if same not in seen:
                seen[same] = f"{prefix}{len(merged) + 1}"
                merged[seen[same]] = node
                if node["class_type"] == SAVE:
                    saves.append(seen[same])
            names[key] = seen[same]
            return names[key]

        for key in graph:
            add(key)
    last = f"{prefix}done"
    merged[last] = {"class_type": DONE, "inputs": {"page": page, **{f"file_{n}": [key, 0] for n, key in enumerate(saves, 1)}}}
    return merged, last


def _link(value, graph):
    return isinstance(value, list) and len(value) == 2 and str(value[0]) in graph and type(value[1]) is int


def change_record(fields, owner, prefix, job, source):
    strength = fields.get("strength", 100)
    if type(strength) is not int or not 10 <= strength <= 100:
        raise Plain("Choose a strength between 10 and 100.")
    session = fields.get("change_session", "")
    address = hashlib.sha256(json.dumps([owner, prefix, session], sort_keys=True).encode()).hexdigest()
    slot = contained(runtime_home, f"{Path(PAGES).parent}/change-results/{address}.json")
    recipe = {k: v for k, v in job.items() if k not in ("input", "seed")}
    key = hashlib.sha256(json.dumps([session, recipe], sort_keys=True).encode() + source).hexdigest()
    return slot, {"key": key, "number": job["seed"], "strength": strength}


def previous_change(slot, current, automatic):
    try:
        last = json.loads(slot.read_text(encoding="utf-8"))
        name = last["run"]
        if last["key"] != current["key"] or not CHANGE_RUN.fullmatch(name):
            return None
        # The screen can advance its number after Run. A strength move keeps the previous batch;
        # running again at the same strength uses the displayed number as usual.
        if last["number"] != current["number"] and not (automatic and last["strength"] != current["strength"]):
            return None
        run = contained(runtime_home, f"output/artpipe/{name}")
        record = json.loads((run / "page/page.json").read_text(encoding="utf-8"))
        if (run / "page/source.png").is_file() and record["steps"] and all(
            (run / step / file).is_file() for step in record["steps"] for file in ("pass-01.png", "mask.png", "changes.json")
        ):
            return name
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def page(fields, *, prefix="", check=True):
    """The graph for ComfyUI, and the folder in which `keep` finds the job again."""
    import comfy_graphs
    import main as art

    owner = {"address": os.environ.get(art_config.PAGE_ADDRESS, ""), "output": str(fields.get("output") or "")}
    clear_left_over(owner)
    name = "page-" + secrets.token_hex(6)
    folder = contained(runtime_home, f"{PAGES}/{name}")
    folder.mkdir(parents=True)
    art.write(folder / "page.json", owner)
    if fields.get("picture"):
        fields = {**fields, "picture": upright(fields["picture"])}
    app = fields["app"]
    doc = art._stage_external_inputs(JOBS[app](fields))[0]
    change = {}
    if app == "change":
        source = art.local(doc["input"]).read_bytes()
        slot, current = change_record(fields, owner, prefix, doc, source)
        change = {"change_slot": slot.name, "change": current}
        if reuse := previous_change(slot, current, fields.get("automatic_number", False)):
            art.write(folder / "page.json", {**owner, **change, "app": app, "reuse": reuse})
            merged, last = merge({}, name, prefix)
            return {"ok": True, "page": name, "graph": merged, "last": last, "pictures": 0}
        (folder / "source.png").write_bytes(source)
    doc = art.chosen(doc)
    steps = art.validate(copy.deepcopy(doc), bindings=art.Bindings(art.ROOT, runtime_home))["steps"]
    if check:
        ready(steps)
    graphs, catalog = {}, {}
    for step in steps:
        if not (graph := comfy_graphs.build(step)):
            continue
        graph = copy.deepcopy(graph)
        art.place(graph, step, f"artpipe/{name}/{step['id']}/pass-01")
        if check:
            comfy_graphs.load_nodes((graph,), catalog)
            if errors := comfy_graphs.validate_graph(graph, catalog, step["id"]):
                raise Plain("This ComfyUI does not have everything the screen needs. Open a terminal in the Artpipe folder, run "
                            "./art comfy stop and ./art comfy start, and press Run again.", json.dumps(errors))
        (folder / step["id"]).mkdir(parents=True, exist_ok=True)
        art.write(folder / step["id"] / "pass-01.api.json", graph)
        graphs[step["id"]] = graph
    cpu_graphs = list(graphs) if app == "cutout" and fields.get("cpu") is True else []
    art.write(folder / "page.json", {**owner, **change, "app": app, "job": doc, "steps": list(graphs),
                                   **({"cpu_graphs": cpu_graphs} if cpu_graphs else {})})
    merged, last = merge(graphs, name, prefix)
    return {"ok": True, "page": name, "graph": merged, "last": last, "pictures": len(graphs)}


def upright(picture):
    """A photo from a phone often lies on its side and says so in the file. ComfyUI turns it, some of our steps do not: turn it once here."""
    from PIL import Image, ImageOps

    path = picture if Path(picture).is_absolute() else code_root / picture
    with Image.open(path) as opened:
        if opened.getexif().get(0x0112, 1) == 1:
            return picture
        folder = contained(runtime_home, "data/artpipe/jobs/inputs")      # beside the other pictures that jobs were given
        folder.mkdir(parents=True, exist_ok=True)
        turned = folder / f"{hashlib.sha256(Path(path).read_bytes()).hexdigest()}-upright.png"
        if not turned.is_file():
            half = turned.with_suffix(f".{secrets.token_hex(4)}.tmp")
            ImageOps.exif_transpose(opened).save(half, "PNG")
            half.replace(turned)
    return str(turned)


def clear_left_over(owner, age=24 * 3600):
    """Pages that were cancelled or failed half-way have no run that owns their files.

    Every ComfyUI clears only after itself: one on another port, or with another output folder, may still be at work on its pages."""
    pages = contained(runtime_home, PAGES)
    for folder in pages.iterdir() if pages.is_dir() and all(owner.values()) else ():
        if not PAGE.fullmatch(folder.name) or time.time() - folder.stat().st_mtime <= age:
            continue
        try:
            record = json.loads((folder / "page.json").read_text(encoding="utf-8"))
            ours = {key: record.get(key) for key in owner} == owner
        except (AttributeError, OSError, ValueError):
            continue
        if ours:
            shutil.rmtree(Path(owner["output"], "artpipe", folder.name), ignore_errors=True)
            shutil.rmtree(folder, ignore_errors=True)


def ready(steps):
    """One sentence with the command that brings what this job lacks."""
    import installation
    import main as art
    import model_registry

    plan = installation.Plan(runtime_home, model_registry.Registry(art.locks()), steps, art.missing_packages)
    if not plan.problems:
        return
    if command := plan.fix():
        size = f" ({plan.download / 2**30:.1f} GB)" if plan.download else ""
        raise Plain(f"This needs files that are not on this computer yet{size}. Open a terminal in the Artpipe folder, run "
                    f"{command} and press Run again.")
    raise Plain("This needs something that is not on this computer yet. Open a terminal in the Artpipe folder, run ./art setup "
                "and press Run again.", ", ".join(plan.problems))


# From the finished pictures to an ordinary run

def keep(name, output, temporary, prompt=None):
    """Run the job of a page over the pictures ComfyUI made for it. `output` and `temporary` are ComfyUI's own folders."""
    import comfy_server
    import main as art

    if not PAGE.fullmatch(name):
        raise ValueError("Invalid page name")
    folder, output = contained(runtime_home, f"{PAGES}/{name}"), Path(output)
    record = json.loads((folder / "page.json").read_text(encoding="utf-8"))
    made, ours = output / "artpipe" / name, contained(runtime_home, f"comfyui/output/artpipe/{name}")
    try:
        if "reuse" in record:
            run = contained(runtime_home, f"output/artpipe/{record['reuse']}")
            original = json.loads((run / "page/page.json").read_text(encoding="utf-8"))
            return keep_change(run, original["steps"], output, Path(temporary), record)
        lost = missed(made, record["job"]["steps"]) if "find" in record["steps"] else ()
        if not ours.exists():       # a run reads what ComfyUI made from its usual place
            shutil.copytree(made, ours)

        def refuse(*args, **kwargs):
            raise RuntimeError("The page did not make a picture that this job needs, and nothing more can be made while the page waits.")

        art.submit = refuse
        # The server cannot stop while it runs this prompt, and whoever holds the usual guard may be waiting for the prompt to end.
        comfy_server.GUARD = folder / "guard"
        done = [{"id": step, "graphs": [{"prompt_id": prompt or name, "sandbox_completed": True, "mirrored_files": True}]} for step in record["steps"]]
        earlier = SimpleNamespace(folder=folder, manifest="page/page.json", unfinished=done, state={"job_name": None},
                                  cpu_graphs=record.get("cpu_graphs", ()))
        result = art.run(record["job"], previous=earlier, job_name=f"page-{record['app']}")
        run = contained(runtime_home, Path(result["manifest"]).parent.as_posix()) if "manifest" in result else None
        if run:
            shutil.move(folder, run / "page")
            (run / "page/guard").unlink(missing_ok=True)
        if not result.get("ok"):
            log = next(iter(sorted(run.rglob("error.log"))), "no error.log") if run else "no run folder"
            raise RuntimeError(f"The run did not finish, {log}: {json.dumps(result, default=str)}")     # the page says the usual sentence, its log all of this
        if record["app"] == "change":
            return keep_change(run, record["steps"], output, Path(temporary), record)
        pictures, looks, note = {"cutout": cut_files, "generate": made_files}[record["app"]](run, record["steps"], made)
        if lost:
            note = f"Not found in this picture, so not in the cutout: {', '.join(lost)}."
        shown = [show(path, title, output / "artpipe" / run.name, output, "output") for path, title in pictures]
        shown += [show(path, path.name, Path(temporary) / "artpipe" / run.name, Path(temporary), "temp") for path in looks]
        return {"ok": True, "run": run.name, "folder": str(run), "note": note, "files": shown}
    finally:
        for left in (made, ours, folder):
            shutil.rmtree(left, ignore_errors=True)


def show(source, name, folder, root, kind, *, once=False):
    """Copy a file to where the page can show it, and say so in ComfyUI's words."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if once:
        if not target.is_file():
            partial = folder / f".{secrets.token_hex(8)}.tmp"
            try:
                shutil.copyfile(source, partial)
                publish_new(partial, target)
            except FileExistsError:
                pass
            finally:
                partial.unlink(missing_ok=True)
    else:
        shutil.copyfile(source, target)
    return {"filename": name, "subfolder": folder.relative_to(root).as_posix(), "type": kind}


def keep_change(run, steps, output, temporary, record):
    current = record.get("change", {})
    strength = current.get("strength", 100)
    pictures = change_files(run, steps, strength=strength)
    shown = [show(path, title, output / "artpipe" / run.name, output, "output", once=True) for path, title in pictures]
    preview = temporary / "artpipe" / run.name / str(strength)
    preview.mkdir(parents=True, exist_ok=True)
    sheet = preview / "What changed.png"
    note = change_sheet(run / "page/source.png", pictures, sheet)
    shown.append({"filename": sheet.name, "subfolder": preview.relative_to(temporary).as_posix(), "type": "temp"})
    if current:
        slot = contained(runtime_home, f"{Path(PAGES).parent}/change-results/{record['change_slot']}")
        slot.parent.mkdir(parents=True, exist_ok=True)
        temp = slot.with_name(f".{secrets.token_hex(8)}.tmp")
        try:
            # Keep the actual render's number, even when the screen picked a new one after Run.
            original = json.loads((run / "page/page.json").read_text(encoding="utf-8"))["change"]
            temp.write_text(json.dumps({**current, "run": run.name, "number": original["number"]}), encoding="utf-8")
            temp.replace(slot)
        finally:
            temp.unlink(missing_ok=True)
    return {"ok": True, "run": run.name, "folder": str(run), "note": note, "files": shown}


def missed(shown, steps):
    """The names of which nothing was found. When that is all of them there is nothing to cut."""
    from PIL import Image

    def empty(step):
        with Image.open(next((shown / step["id"]).glob("*.png"))) as mask:
            return not mask.convert("L").getextrema()[1]

    def names(step):
        return step["set"]["3.text"].replace(f":{EACH}", "")

    if empty(steps[0]):
        raise Plain(f"Nothing like \"{names(steps[0])}\" was found in this picture. Use a plainer name, or leave the field empty "
                    "to cut out what stands in front.")
    return [names(step) for step in steps[1:] if step["id"].startswith("name-") and empty(step)]


# What the person gets to see: finished pictures with their names, pictures that only help to look, one sentence

def made_files(run, steps, made):
    return [(run / step / "pass-01.png", f"{step}.png") for step in steps], [], ""


def mix_change(source, joined, mask, strength):
    """Interpolate the already feathered result, in premultiplied RGBA where the join has weight."""
    import numpy as np
    from PIL import Image

    if source.size != joined.size or joined.size != mask.size:
        raise ValueError("The source, change and join mask must have the same size.")
    changed = np.asarray(mask.convert("L")) > 0
    out = np.array(source.convert("RGBA"))
    old = out[changed].astype(np.uint32)
    new = np.asarray(joined.convert("RGBA"))[changed].astype(np.uint32)
    old_weight = old[:, 3] * (100 - strength)
    new_weight = new[:, 3] * strength
    weight = old_weight + new_weight
    visible = weight > 0
    rgb = old[:, :3].copy()  # Retain hidden source colours where both images are transparent.
    rgb[visible] = ((old[visible, :3] * old_weight[visible, None] + new[visible, :3] * new_weight[visible, None]
                     + weight[visible, None] // 2) // weight[visible, None])
    out[changed] = np.column_stack((rgb, (weight + 50) // 100))
    return Image.fromarray(out)


def change_files(run, steps, *, strength=100):
    """The drafts, joined into the source. First the one whose join left the fewest open questions."""
    from PIL import Image

    drafts = sorted(((json.loads((run / step / "changes.json").read_text(encoding="utf-8")), step) for step in steps), key=lambda d: doubts(d[0]))
    if not any(facts["changed_share"] for facts, _ in drafts):
        raise Plain("None of these pictures came out changed. Say what to change in plainer words, or press Run again.")
    pictures = []
    for n, (_, step) in enumerate(drafts, 1):
        path = run / step / "pass-01.png"
        name = f"{n}-{step}.png"
        if strength != 100:
            mixed = path.with_name(f"strength-{strength}.png")
            if not mixed.is_file():
                with Image.open(run / "page/source.png") as source, Image.open(path) as joined, Image.open(path.with_name("mask.png")) as mask:
                    partial = mixed.with_name(f".{secrets.token_hex(8)}.tmp")
                    try:
                        mix_change(source, joined, mask, strength).save(partial, format="PNG")
                        publish_new(partial, mixed)
                    except FileExistsError:
                        pass
                    finally:
                        partial.unlink(missing_ok=True)
            path, name = mixed, f"{n}-{step}-strength-{strength}.png"
        pictures.append((path, name))
    return pictures


def doubts(facts):
    """Sort key over what the join wrote down. Drafts without a difference keep the order of their numbers."""
    if not facts["changed_share"]:
        return (True,)
    return (False, not facts["fits"], facts["wide_change_taken"], not facts["line_border_fits"], len(facts.get("taken_changes") or ()))


def change_contours(source, picture, size):
    """Trace visible changes with the unnamed join's area and mark thresholds."""
    import cv2
    import numpy as np
    from PIL import Image
    from edit_unnamed import AGREE, visible_difference

    if source.size != picture.size:
        raise ValueError("The source and joined picture must have the same size.")
    # Compare on both grounds so an opacity change counts even if it disappears against one ground.
    analysis = source.copy()
    analysis.thumbnail((512, 512), Image.Resampling.BOX)
    picture = picture.resize(analysis.size, Image.Resampling.BOX)
    grounds = (0,) if all(im.getchannel("A").getextrema() == (255, 255) for im in (analysis, picture)) else (0, 255)
    differences = []
    for level in grounds:
        ground = Image.new("RGBA", analysis.size, (level, level, level, 255))
        before = Image.alpha_composite(ground, analysis).convert("RGB")
        after = Image.alpha_composite(ground, picture).convert("RGB")
        differences.append(np.asarray(after, dtype=np.float32) - np.asarray(before, dtype=np.float32))
    difference = np.concatenate(differences, axis=2)
    visible = visible_difference(difference, AGREE)
    count, labels = cv2.connectedComponents(visible.astype(np.uint8), connectivity=8)
    # A strong single pixel can appear as a small patch after the join's blur.
    support = np.bincount(labels[np.max(np.abs(difference), axis=2) >= AGREE[0]], minlength=count)
    support[0] = 0
    visible = support[labels] >= 2
    scaled = cv2.resize(visible.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    mask = (scaled >= .5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = (stats[:, cv2.CC_STAT_AREA] >= 6) & (np.arange(count) != 0)
    mask = keep[labels].astype(np.uint8)
    # Close gaps of a few thumbnail pixels and leave room between the line and the change.
    nearby = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, nearby)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(contour, 1.2, True) for contour in contours]


def change_sheet(source_path, pictures, target):
    """Make a temporary overview of the pictures in the order the screen shows them."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(source_path) as opened:
        source = opened.convert("RGBA")
    cols = 4 if len(pictures) > 4 else min(2, len(pictures))
    rows = (len(pictures) + cols - 1) // cols
    cell_w, cell_h, edge, header = 270, 222, 14, 49
    sheet = Image.new("RGB", (cols * cell_w + 2 * edge, rows * cell_h + header + edge), "#171b22")
    text = ImageDraw.Draw(sheet)
    text.text((edge + 5, 10), "What changed", fill="white", font=ImageFont.load_default(27))
    font = ImageFont.load_default(19)
    unchanged = []
    ink = (255, 221, 54)
    canvas = np.array(sheet)
    for n, (path, _) in enumerate(pictures, 1):
        with Image.open(path) as opened:
            picture = opened.convert("RGBA")
        thumb = picture.copy()
        thumb.thumbnail((cell_w - 18, cell_h - 37), Image.Resampling.LANCZOS)
        w, h = thumb.size
        contours = change_contours(source, picture, thumb.size)
        if not contours:
            unchanged.append(str(n))
        row, col = divmod(n - 1, cols)
        x, y = edge + col * cell_w + (cell_w - w) // 2, header + row * cell_h + 28 + (cell_h - 37 - h) // 2
        ground = Image.new("RGBA", thumb.size, "#636a73")
        ground.alpha_composite(thumb)
        canvas[y:y+h, x:x+w] = ground.convert("RGB")
        contours = [contour + np.array([x, y], dtype=np.int32) for contour in contours]
        cv2.polylines(canvas, contours, True, (12, 14, 18), 6, cv2.LINE_AA)
        cv2.polylines(canvas, contours, True, ink, 2, cv2.LINE_AA)
    sheet = Image.fromarray(canvas)
    text = ImageDraw.Draw(sheet)
    for n in range(1, len(pictures) + 1):
        row, col = divmod(n - 1, cols)
        text.text((edge + col * cell_w + cell_w // 2, header + row * cell_h + 12),
                  str(n), fill="white", font=font, anchor="mm")
    partial = target.with_name(f".{secrets.token_hex(8)}.tmp")
    try:
        sheet.save(partial, format="PNG")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    description = "The sheet outlines visible changes. Small or faint differences may fall outside the lines."
    if not unchanged:
        return description
    numbers = ", ".join(unchanged[:-1]) + " and " + unchanged[-1] if len(unchanged) > 1 else unchanged[0]
    label = f"Pictures {numbers} look unchanged." if len(unchanged) > 1 else f"Picture {numbers} looks unchanged."
    return f"{label}\n{description}"


def cut_files(run, steps, made):
    """The cutout, and the same on two loud grounds, where a leftover edge or a hole is seen at once."""
    from PIL import Image

    source = next(path for path in (run / "cutout/cutout.png", run / "cutout/pass-01.png") if path.is_file())
    looks = []
    with Image.open(source) as opened:
        picture = opened.convert("RGBA")
    (run / "page").mkdir(exist_ok=True)
    for name, colour in choices()["grounds"].items():
        ground = Image.new("RGBA", picture.size, (*colour, 255))
        ground.alpha_composite(picture)
        looks.append(run / "page" / f"{name}.png")
        ground.convert("RGB").save(looks[-1])
    return [(source, "cutout.png")], looks, ""


# The two commands the nodes start

def add_commands(sub):
    app = sub.add_parser("app", help="the two halves of a simple screen in ComfyUI, started by its nodes; the request is JSON on stdin")
    app.add_argument("half", choices=("page", "keep"))


def command(args: argparse.Namespace):
    import sys

    try:
        request = json.loads(sys.stdin.read())
        if args.half == "page":
            return page(request, prefix=request.get("prefix", ""))
        return keep(request["page"], request["output"], request["temporary"], request.get("prompt"))
    except Plain as exc:
        return {"ok": False, "code": "page", "error": str(exc), "details": exc.details}
    except Exception:
        return {"ok": False, "code": "page_failed", "error": "", "details": traceback.format_exc()}     # the node has the sentence for it
