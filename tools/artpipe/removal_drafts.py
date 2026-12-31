"""What a caller asks of the drafts that take a thing away: which model draws, in whose words, for which removal.

`layerwork`, `layerfill` and the removal edit share these three fields:

- `edit_model`: the model of the drafts, klein-4b when left out.
- `prompt`: the caller's whole sentence. It is sent as it is instead of the built "Remove ...".
- `drafts`: several asks in one call, each {"edit_model"?, "prompt"?, "for"?}. All drafts come on one sheet. An ask without
  `prompt` uses the built sentence. `for` names the removal it belongs to where one call has several.

An ask whose model failed stays in the saved state (`failed_drafts`) with its model, sentence, seed and error. `redraw: "failed"`
beside the field that names the saved state (`SAVED`) draws only those again."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

DEFAULT = "klein-4b"
FIELDS = ("edit_model", "prompt", "drafts")
KEYS = ("edit_model", "prompt", "for", "seeds")
SAVED = {"edit": "rejoin", "layerwork": "emptied", "layerfill": "proposals"}      # the field that names earlier drafts
REPORTS = ("removal.json", "peel_state.json", "fill.json")
SETTINGS = ("steps", "cfg", "sampler", "scheduler", "negative", "denoise", "loras", "size", "width", "height")
ONLY_NAMED = ("flux3-klein",)           # drawn with only where the caller names it, and after an equally clean draft of another model
LONG_FORM = ("flux3-klein",)            # wants every visible part, what then shows and what stays spelled out
# {model: ((card in GiB, peak+reserve in MiB), ...)}. Measured at 1216x896..1456x1024 on 16 GiB (UNET in VRAM, TE evicted) and 24 GiB.
PEAKS = {"flux3-klein": ((16, 12800), (24, 19668))}
VRAM_FLOOR = {"flux3-klein": 12288}     # minimum free VRAM (MiB) without spilling the 10,583 MiB UNET to main RAM
SECONDS = {"flux3-klein": (16, 27)}     # one draft on 16-24 GiB card, warm to cold
LONG_EXAMPLE = (
    "Remove both arms of the woman: the sleeves, the forearms and the hands, and the shadow they cast on the vest. The vest "
    "now shows its whole unbroken front, with its buttons, pockets and seams, in the same drawn style. Fill the area beside "
    "the body with the plain grey background. The head, the hair, the legs and the boots stay unchanged."
)


def canonical(name):
    """The model's one name here. `klein` is klein-4b."""
    from layer_fill_shared import SUPPORTED_EDIT_MODELS

    model = str(name or DEFAULT).strip().lower()
    if model not in SUPPORTED_EDIT_MODELS:
        raise ValueError(f"unsupported edit_model {name!r}: it cannot draw a removal. Name one of {', '.join(SUPPORTED_EDIT_MODELS)}.")
    return DEFAULT if model == "klein" else model


def named(step):
    """Whether the caller names the model of the drafts here."""
    return bool(step.get("edit_model") or step.get("drafts") or step.get("redraw"))


def asks(step, usual=None):
    """The asks of a call, in the caller's order: [{"edit_model", "prompt"?, "for"?}]. `usual` is the model where none is named.

    A sentence is kept to the letter: the plan shows what is sent."""
    if step.get("redraw"):
        rows = [{"edit_model": canonical(row["edit_model"]), "prompt": row["prompt"]} for row in failed(step)]
        return [row for i, row in enumerate(rows) if row not in rows[:i]]
    model = canonical(step.get("edit_model") or usual)
    rows = step.get("drafts") or [{k: step[k] for k in ("prompt",) if step.get(k)}]
    out = []
    for row in rows:
        ask = {"edit_model": canonical(row.get("edit_model") or model)}
        for key in ("prompt", "for"):
            if str(row.get(key) or "").strip():
                ask[key] = str(row[key])
        if row.get("seeds"):
            ask["seeds"] = list(row["seeds"])
        if ask not in out:
            out.append(ask)
    return out


def models(step, usual=None):
    return list(dict.fromkeys(ask["edit_model"] for ask in asks(step, usual)))


def check(step, *, removals=(), usual=None):
    """Refuse what no draft could follow. `removals`: names of the call's removals where they are known already."""
    drafts = step.get("drafts")
    if (again := step.get("redraw")) is not None:
        if again != "failed":
            raise ValueError('redraw takes "failed": it draws again only the asks whose model failed.')
        if given := [key for key in FIELDS if step.get(key) is not None]:
            raise ValueError(f"redraw keeps model, sentence and seed of the failed asks. Leave out {', '.join(given)}.")
        return asks(step)
    if step.get("prompt") is not None and not isinstance(step["prompt"], str):
        raise ValueError("prompt must be the whole sentence of the draft, as text.")
    if drafts is not None:
        if not isinstance(drafts, list) or not drafts or not all(isinstance(row, dict) for row in drafts):
            raise ValueError('drafts must be a list such as [{"edit_model": "klein-4b"}, {"edit_model": "klein-4b", "prompt": "..."}].')
        for row in drafts:
            if unknown := sorted(row.keys() - set(KEYS)):
                raise ValueError(f"An entry of drafts takes {', '.join(KEYS)}, not {', '.join(unknown)}.")
            if any(row.get(key) is not None and (not isinstance(row[key], str) or not row[key].strip())
                   for key in ("edit_model", "prompt", "for")):
                raise ValueError("edit_model, prompt and for on a drafts entry must be texts that are not empty.")
            if "seeds" in row:
                seeds = row["seeds"]
                if (not isinstance(seeds, list) or not seeds
                        or any(type(seed) is not int or not 0 <= seed < 2**63 for seed in seeds)
                        or len(set(seeds)) != len(seeds)):
                    raise ValueError("drafts.seeds takes a non-empty list of distinct integer seeds from 0 to 2**63 - 1.")
        if step.get("prompt"):
            raise ValueError("Give the sentence inside `drafts`, or leave `drafts` out: a sentence belongs to one draft.")
    rows = asks(step, usual)
    if step.get("show_target") == "hole" and any("prompt" in ask for ask in rows):
        raise ValueError("show_target=hole draws on a painted hole, and your own sentence is drawn on the whole unmarked picture. "
                         "Leave show_target out.")
    if removals:
        of(rows, None, removals)
    return rows


def of(rows, name, removals):
    """The asks for the removal `name`, without `for`. An own sentence must say which of several removals it means."""
    known = list(dict.fromkeys(removals))
    for ask in rows:
        if ask.get("for") and ask["for"] not in known:
            raise ValueError(f"drafts names {ask['for']!r} in `for`, and this call removes {', '.join(known)}.")
        if len(known) > 1 and "prompt" in ask and not ask.get("for"):
            raise ValueError(f"This call removes {len(known)} things ({', '.join(known)}). Say in `for` which one your sentence is about.")
    mine = [{k: v for k, v in ask.items() if k != "for"} for ask in rows if ask.get("for") in (None, name)]
    return mine or [{"edit_model": rows[0]["edit_model"]}]


def model_order(asks):
    """Render each model together while keeping caller-order IDs."""
    models = list(dict.fromkeys(ask["edit_model"] for ask in asks))
    return sorted(enumerate(asks), key=lambda row: models.index(row[1]["edit_model"]))


def pick_row(rows, choice, failed=None):
    """The stable ID or one-based number printed on a draft sheet."""
    value = str(choice).strip()
    if value.isdigit():
        index = int(value) - 1
        row = rows[index] if 0 <= index < len(rows) else None
    else:
        row = next((item for item in rows if item.get("id") == value), None)
    if row is None:
        raise ValueError(f"candidate {choice!r} not found among fitted candidates {[item.get('id') for item in rows]}"
                         + not_drawn(choice, failed))
    return row


def suffix(number):
    """What the drafts of ask `number` (from 0) carry at the end of their ID."""
    return f"_d{number + 1}" if number else ""


# -- asks whose model failed ----------------------------------------------------------------------------
def failed(step):
    """The rows of the saved state that `redraw` draws again. Says what is wrong where there is none."""
    key = SAVED.get(step.get("kind"), "rejoin")
    if not (ref := step.get(key)):
        raise ValueError(f"redraw goes with `{key}`, which names the saved drafts.")
    if (doc := _report(ref)) is None:
        raise ValueError(f"redraw needs drafts that are saved already, and there are none at {key}={ref!r}. Name a finished run, such as @RUN:STEP.")
    rows = doc.get("failed_drafts") or ()
    if isinstance(rows, dict):                          # a layerfill keeps them by layer
        rows = rows.get(failed_layer(doc)) or ()
    if not rows:
        raise ValueError("no draft failed there, so there is nothing to draw again." if not doc.get("errors") else
                         "these drafts are of an older version, which kept the error and not the ask. Draw the ask in a new step.")
    return list(rows)


def failed_layer(doc):
    """The layer of a layerfill report whose drafts are open."""
    return (doc.get("sequence") or {}).get("current") or doc.get("layer")


def _report(ref):
    from paths import code_root, runtime_home

    path = str(ref)
    if path.startswith("@"):
        run, _, rest = path[1:].partition(":")
        if not rest:
            return None                                 # a step of the same job has no drafts yet
        path = runtime_home / "output/artpipe" / run / rest
    path = Path(path) if Path(path).is_absolute() else code_root / path
    for file in ([path / name for name in (*REPORTS, "work/whole/peel_state.json", "work/hidden/peel_state.json", "work_behind/peel_state.json")] if path.is_dir()
                 else [path, path.with_suffix(".json")]):
        try:
            doc = json.loads(file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict):
            return doc
    return None


def not_drawn(choice, rows):
    """What to add where a caller picks a draft whose model failed, or ""."""
    wanted = str(choice).removesuffix("_tight_join").removesuffix("_own")
    row = next((row for row in rows or () if row.get("id") == wanted), None)
    return (f". {wanted} was asked of {row['edit_model']} with seed {row['seed']} and failed: {row['error']}. "
            '`redraw: "failed"` draws the failed ones again' if row else "")


def failed_notes(rows):
    """One sentence for all failed asks of a call, or nothing."""
    if not rows:
        return []
    told = "; ".join(f"{row['id']} with {row['edit_model']}, seed {row['seed']}: {row['error']}" for row in rows)
    return [f'Not drawn: {told}. `redraw: "failed"` with these saved drafts draws only them again.']


# -- what a plan says -----------------------------------------------------------------------------------
def recipe(model):
    """The settings `model` draws a removal with, as far as its own step or graph names them."""
    import layer_fill_shared

    if model in LONG_FORM:
        nodes = layer_fill_shared._build_flux3_edit_graph("in.png", "", 0, 1024, 1024)
        sampler = nodes["11"]["inputs"]
        return {**{k: sampler[k] for k in ("steps", "cfg", "scheduler", "denoise")}, "sampler": sampler["sampler_name"], "negative": ""}
    return layer_fill_shared._build_edit_step("draft", Path("in.png"), "", 0, model, Path("."), width=1024, height=1024)


def unused(step, model):
    """Settings of the caller that the drafts of `model` do not take."""
    drawn = recipe(model)
    return [key for key in SETTINGS if step.get(key) is not None and step[key] != drawn.get(key)]


def _unused_notes(step, rows):
    out = []
    for model in dict.fromkeys(ask["edit_model"] for ask in rows):
        if left := unused(step, model):
            drawn = {k: v for k, v in recipe(model).items() if k in SETTINGS and v != ""}
            ids = [f"draft {number}" for number, ask in enumerate(rows, 1) if ask["edit_model"] == model] if len(rows) > 1 else []
            out.append(f"Not used by {model}" + (f" ({', '.join(ids)})" if ids else "") + f": {', '.join(left)}. "
                       f"It draws a removal with its own {', '.join(f'{k} {v}' for k, v in drawn.items())}"
                       + (" and an empty negative." if "negative" in left and model in LONG_FORM else "."))
    return out


def notes(step, usual=None):
    """What a plan says about the asks."""
    rows, out = asks(step, usual), []
    if step.get("redraw"):
        return [f"Draws again {row['id']} with {row['edit_model']}, seed {row['seed']}: \"{row['prompt']}\"." for row in failed(step)]
    if len(rows) > 1 or named(step) or any("prompt" in ask for ask in rows):
        for number, ask in enumerate(rows):
            tail = suffix(number)
            ids = f"IDs ending in {tail}" if tail else "IDs without an ending" if len(rows) > 1 else ""
            out.append(f"Drafts with {ask['edit_model']}" + (f" for {ask['for']}" if ask.get("for") else "")
                       + (f' in your words: "{ask["prompt"]}"' if "prompt" in ask else " with the built sentence")
                       + (f" ({ids})" if ids else "")
                       + (f" with seeds {ask['seeds']}" if ask.get("seeds") else "") + ".")
    for model in dict.fromkeys(ask["edit_model"] for ask in rows if "prompt" not in ask and ask["edit_model"] in LONG_FORM):
        out.append(f"{model} follows a long instruction and answers a short one poorly. Give it your own sentence in `prompt`: name every "
                   f'visible part that goes, what shows in its place and what stays. Example: "{LONG_EXAMPLE}"')
    return out + _unused_notes(step, rows)


# -- the size a model draws at ---------------------------------------------------------------------------
NATIVE_PIXELS = {"flux3-klein": 1_500_000}      # measured without a loss up to here
SMALLER_PIXELS = 1_350_000                      # and larger pictures at the next eighth that is not above this


def frame(model, width, height):
    """How `model` draws a picture of this size: {"content": (w, h), "canvas": (w, h)}, or None where its own step does all.

    The content keeps the aspect of the source. The canvas goes on to the next 16 px at the right and below, and is cut back."""
    if model not in NATIVE_PIXELS:
        return None
    share = 1.0
    if width * height > NATIVE_PIXELS[model]:
        share = next((n / 8 for n in range(7, 0, -1) if width * height * (n / 8) ** 2 <= SMALLER_PIXELS),
                     (SMALLER_PIXELS / (width * height)) ** 0.5)
    elif min(width, height) < 256:
        share = 256 / min(width, height)
    content = (max(1, round(width * share)), max(1, round(height * share)))
    return {"content": content, "canvas": tuple(-(-side // 16) * 16 for side in content), "share": share}


def framed(path, model, width, height):
    """The picture file that `model` gets, written beside `path` where it is not `path` itself, and its size."""
    from PIL import Image, ImageOps
    import numpy as np

    how = frame(model, width, height)
    if how is None or how["canvas"] == (width, height):
        return path, width, height
    out = path.with_name(f"{path.stem}.{model}{path.suffix}")
    if not out.is_file():
        with Image.open(path) as im:
            small = ImageOps.exif_transpose(im).convert("RGB").resize(how["content"], Image.Resampling.LANCZOS)
        (cw, ch), (w, h) = how["canvas"], how["content"]
        Image.fromarray(np.pad(np.asarray(small), ((0, ch - h), (0, cw - w), (0, 0)), mode="edge")).save(out)
    return out, *how["canvas"]


def unframed(png, model, width, height):
    """The drawn file at the size of the source: the canvas cut back to the picture, then scaled. `png` itself where nothing is to do."""
    from PIL import Image

    how = frame(model, width, height)
    if how is None or how["canvas"] == (width, height):
        return png
    out = png.with_name(f"{png.stem}-source-size.png")
    with Image.open(png) as im:
        drawn = im.convert("RGB")
    # A canvas of another size than asked still holds the picture in the same share of it.
    box = (0, 0, drawn.width * how["content"][0] / how["canvas"][0], drawn.height * how["content"][1] / how["canvas"][1])
    drawn.resize((width, height), Image.Resampling.LANCZOS, box=box).save(out)
    return out


def drawn_at(model, width, height):
    """What a candidate keeps of a smaller drawing, or {}."""
    how = frame(model, width, height)
    return {"drawn_at": list(how["content"])} if how and how["share"] < 1 else {}


def size_notes(candidates):
    """One sentence for each model that drew below the size of the source."""
    found = dict.fromkeys((str(c.get("engine")), tuple(c["drawn_at"])) for c in candidates if c.get("drawn_at"))
    return [f"{model} drew at {w} x {h} and the draft was brought back to the size of the source, "
            "so the paint in the freed place is a little softer." for model, (w, h) in found]


# -- licence, weights and memory -----------------------------------------------------------------------
def licences(names):
    """{model: licence facts}, one row for each named model."""
    import layer_steps

    return {name: dict(layer_steps.shared_fill_spec(name)["licence"]) for name in names}


def weights(names, locks):
    """The pinned files of all named models, each once."""
    import layer_fill_shared
    import layer_steps
    import model_profiles
    import model_records
    import supplied_graph

    files = {}
    for name in names:
        spec = layer_steps.shared_fill_spec(name)
        if spec["file"]:
            graph = layer_fill_shared._build_flux3_edit_graph("input.png", "", 0, 1024, 1024)
            rows = supplied_graph.pinned(supplied_graph.models(graph), locks)[0]
        elif model_records.has_profile(spec["profile"]):
            rows = model_profiles.weight_rows({spec["profile"]: model_profiles.load(spec["profile"])}, locks)
        else:
            rows = []
        files.update({row["path"]: row for row in rows})
    return list(files.values())


def vram_mib(names, total=None):
    """The largest measured need among models that carry their figure here, or None: the profiles know the others.

    `total`: the card's memory in MiB. A smaller card holds less at once; without it the need with everything loaded counts."""
    import math
    found = []
    gib = math.ceil(total / 1024) if total else None
    for rows in (PEAKS[name] for name in names if name in PEAKS):
        fit = [row for row in rows if gib and row[0] <= gib]
        found.append(fit[-1][1] if fit else rows[0][1] if total else rows[-1][1])
    return max(found, default=None)


def vram_floor(names):
    """Minimum free VRAM (MiB) needed without spilling the active model to main RAM, or None."""
    return max((VRAM_FLOOR[name] for name in names if name in VRAM_FLOOR), default=None)


def small_card_note(models, total_mib):
    """One-sentence note when FLUX.3 runs on a card below its VRAM floor (part lies in main memory)."""
    floor = vram_floor(["flux3-klein"])
    if total_mib is None or floor is None or total_mib >= floor or "flux3-klein" not in models:
        return None
    return "FLUX.3 is slow on this card because part of it lies in main memory; Klein is the quicker choice."


def step_small_card_note(step, total_mib):
    """Return `small_card_note` when `step` draws with FLUX.3 on a card below its VRAM floor."""
    floor = vram_floor(["flux3-klein"])
    if total_mib is None or floor is None or total_mib >= floor or not isinstance(step, dict):
        return None
    drawn = list(of_step(step))
    if step.get("kind") == "layerise" and step.get("edit_model"):
        with contextlib.suppress(ValueError):
            drawn.append(canonical(step["edit_model"]))
    elif step.get("kind") == "comfygraph" and step.get("graph"):
        with contextlib.suppress(Exception):
            from capabilities.comfygraph.plan import _graph
            g = step["graph"] if isinstance(step["graph"], dict) else _graph(step, max_bytes=2 * 1024 * 1024)
            vals = [v for n in g.values() for v in n.get("inputs", {}).values()] if isinstance(g, dict) else []
            vals.extend(v for v in (step.get("set") or {}).values() if isinstance(v, str))
            if any(isinstance(v, str) and "flux3-image-klein" in v.lower() for v in vals):
                drawn.append("flux3-klein")
    return small_card_note(drawn, total_mib)


def of_step(step):
    """The models that the drafts of a planned step name, of any of the three kinds, or []."""
    if not named(step):
        return []
    if step["kind"] == "edit":
        import remove_shared

        return remove_shared.models(step)
    if step["kind"] == "layerwork":
        from capabilities.layerwork.plan import models as drawn

        return drawn(step)
    if step["kind"] == "layerfill":
        from capabilities.layerfill.plan import named_models

        return named_models(step)
    return []


# -- what a sheet says about its drafts ----------------------------------------------------------------
def without_named_only(candidates):
    """The drafts a choice without an eye may take in the layers: none of a model that only a caller names, unless nothing else was drawn."""
    return [c for c in candidates if c.get("engine") not in ONLY_NAMED] or list(candidates)


def groups(candidates):
    """[(model, sentence, [IDs])] in the order of the sheet. Second joins of a draft stay with it."""
    found = {}
    for c in candidates:
        found.setdefault((str(c.get("engine") or ""), str(c.get("prompt") or "")), []).append(str(c.get("id")))
    return [(model, sentence, ids) for (model, sentence), ids in found.items()]


def told(candidates):
    """Whether the sheet has to say which draft is whose: several models, another than the usual one, or the caller's words."""
    engines = {canonical(c["engine"]) if c.get("engine") in ("klein", None) else c["engine"] for c in candidates if c.get("prompt")}
    return bool(engines - {DEFAULT}) or any(c.get("own_words") for c in candidates)


def with_legend(sheet, candidates):
    """The sheet with each model, its sentence and the IDs of its drafts below. Unchanged where one usual model drew."""
    from PIL import Image, ImageDraw

    if not told(candidates):
        return sheet
    from joint_under import _ui_font

    font, pad, line = _ui_font(14), 10, 19
    width = max(sheet.width, 640)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    rows = []
    for model, sentence, ids in groups(candidates):
        rows.append((f"{model}: {', '.join(ids)}", (255, 220, 120)))
        rows.extend((text, (225, 228, 232)) for text in _wrapped(probe, sentence, font, width - 2 * pad - 14))
    for note in size_notes(candidates):
        rows.extend((text, (225, 228, 232)) for text in _wrapped(probe, note, font, width - 2 * pad - 14))
    out = Image.new("RGB", (width, sheet.height + len(rows) * line + 2 * pad), (24, 26, 32))
    out.paste(sheet.convert("RGB"), (0, 0))
    draw, y = ImageDraw.Draw(out), sheet.height + pad
    for text, colour in rows:
        head = colour == (255, 220, 120)
        draw.text((pad if head else pad + 14, y), text, fill=colour, font=font)
        y += line
    return out


def _wrapped(draw, text, font, width):
    lines, now = [], ""
    for word in text.split():
        longer = f"{now} {word}".strip()
        if now and draw.textlength(longer, font=font) > width:
            lines.append(now)
            longer = word
        now = longer
    return [*lines, now] if now else lines


def on_sheet(path, candidates):
    """Add the legend to a saved sheet."""
    from PIL import Image

    if path and told(candidates):
        with Image.open(path) as im:
            sheet = im.convert("RGB")
        with_legend(sheet, candidates).save(path)
    return path


def review_sheet(tiles):
    """The numbered draft sheet shared by add, replace and remove."""
    import textwrap
    from PIL import Image, ImageDraw

    width, height = 350, 264
    labels = [textwrap.fill(note, width=47) for _, _, note in tiles]
    tile_height = height + 13 * max((note.count("\n") for note in labels), default=0)
    sheet = Image.new("RGB", (3 * width, ((len(tiles) + 2) // 3) * tile_height), "#252930")
    draw = ImageDraw.Draw(sheet)
    for index, ((tile_label, image, _), note) in enumerate(zip(tiles, labels)):
        x, y = index % 3 * width, index // 3 * tile_height
        image.thumbnail((width - 8, height - 38))
        sheet.paste(image, (x + (width - image.width) // 2, y + 18), image)
        draw.text((x + 4, y + 2), tile_label, fill="white")
        if note:
            draw.multiline_text((x + 4, y + height - 16), note, fill="#f1c48b", spacing=2)
    return sheet
