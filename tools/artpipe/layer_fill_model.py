"""Model fill for hidden layer areas: redraw what the CPU fill guessed under the layers above.

`layer_fill` completes every hidden pixel on the CPU first; the shared generative engine (`shared`, backed by
`layer_fill_shared.fill_behind` and `draft_join.join`) then redraws only the pixels that are fully hidden
(covered at least FULL by normal layers above), so the recomposite stays exact.

- `cpu`: keep the CPU fill (plain flat backgrounds or no GPU).
- `shared` (default via `auto`; also accepts legacy `source` with a plain note): delegates to
  `layer_fill_shared.fill_behind`, using FLUX.2 Klein or the picture's own checkpoint and LoRAs when a
  source recipe is supplied.

`guarded` runs the engine once and records advisory facts and notes from `layer_fill_check` without refusing
or falling back to the CPU fill because of a measured number. Only an engine crash stops the step.

LICENCE holds the facts plan and describe report, so the caller decides.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ENGINES = ("cpu", "shared")
DEFAULT_ENGINE = "shared"
REMOVED_ENGINES = {
    "qwen_layered": "Fill engine 'qwen_layered' was removed. Use 'auto' (shared fill with FLUX.2 Klein) or 'cpu' for plain flat backgrounds.",
    "sdxl": "Fill engine 'sdxl' was removed. Use 'auto' (shared fill with FLUX.2 Klein) or 'cpu' for plain flat backgrounds.",
    "clean_plate": "Fill engine 'clean_plate' was removed. Use 'auto' (shared fill with FLUX.2 Klein) or 'cpu' for plain flat backgrounds.",
    "subject_alone": "Fill engine 'subject_alone' was removed. Use 'auto' (shared fill with FLUX.2 Klein) or 'cpu' for plain flat backgrounds.",
    "layerdiffuse": "Fill engine 'layerdiffuse' was removed. Use 'auto' (shared fill with FLUX.2 Klein) or 'cpu' for plain flat backgrounds.",
}
SOURCE_ALIAS_NOTE = "Fill engine 'source' now runs the shared fill with the picture's recipe."

FULL = 0.998            # cover by the layers above that counts as fully hidden
FULL_VISIBLE = 0.998    # visibility that counts as showing the layer's own colour
MIN_PIXELS = 32         # smaller hidden areas keep the CPU fill
MIN_SCENE_SHARE = 0.005  # a scene layer needs a second peel when higher scene layers hide this share
MAX_STEPS = 24          # steps per Artpipe run, so one run stays well inside a GPU lease
MAX_PASSES = 20         # model passes one picture may take
MAX_SECONDS = 300       # and the time after which no further pass starts
SETTLE = 1 / 20         # share of the longer side over which a fill can ease into its surroundings
RETRY = ("seed",)       # kept for saved job option validation; layer_fill_check is notes-only (no refusal/retry)
CHECKS = ("pixels", "look", "off")           # advisory notes only; look adds SAM 3 (heads, faces, people)
LICENCE = {
    "cpu": {"license": "n/a", "commercial_use": "yes", "commercial_outputs": "yes", "weights": []},
    "shared": {"license": "Apache-2.0", "commercial_use": "yes", "commercial_outputs": "yes",
               "weights": ["flux-2-klein-4b", "qwen_3_4b", "flux2-vae"],
               "notes": "FLUX.2 Klein shared fill (or the picture's own checkpoint and LoRAs when supplied); see LICENSES.md."},
    # Kept for capabilities/layershadow/plan.py while shadows are rebuilt separately; not a layerfill engine.
    "sdxl": {"license": "CreativeML Open RAIL++-M", "commercial_use": "yes", "commercial_outputs": "yes",
             "weights": ["sdxl base", "sdxl-inpaint-01"],
             "notes": "OpenRAIL use restrictions apply; see LICENSES.md."},
}
RECIPE_KEYS = ("engine", "model", "prompt", "negative", "loras", "seed", "cfg", "steps", "sampler", "scheduler",
               "image_engine", "size",
               "schema", "family", "kin", "checkpoint", "folder", "vae", "clip_skip", "hires", "parts", "facts", "profile", "stand_in")
IMAGE_ENGINES = ("sdxl", "klein", "zimage", "anime")
ROLE_NEGATIVE = {"background": "person, character, figure, face"}
PROMPTS = {
    "background": "empty background scenery continuing naturally, no people, no objects in front",
    "figure": "the same character's body and clothing continuing naturally, same colours and drawing style",
    "part": "the same character's body and clothing continuing naturally, same colours and drawing style",
}


def removed_message(name):
    """Plain migration message for a removed fill engine, or None."""
    return REMOVED_ENGINES.get(name)


def normalize_engine(name):
    """Map legacy `source` to `shared`; raise a plain migration message for removed engines."""
    if name in REMOVED_ENGINES:
        raise ValueError(REMOVED_ENGINES[name])
    if name == "source":
        return "shared"
    return name


def targets(ls, *, full=FULL, min_pixels=MIN_PIXELS):
    """{layer name: bool (H, W)} of completed pixels fully hidden by normal layers above."""
    hidden = ls.hidden_masks(threshold=full)
    out = {}
    for layer in ls.ordered():
        if layer.blend != "normal" or layer.completed is None or layer.role == "shadow":
            continue
        mask = layer.completed & hidden[layer.name] & (layer.alpha > 0)
        if int(mask.sum()) >= min_pixels:
            out[layer.name] = mask
    return out


def prompt_for(layer, recipe=None):
    if layer.role in PROMPTS:
        base = PROMPTS[layer.role]
    else:
        kind = "".join(c if c.isalpha() else " " for c in layer.name).split()
        kind = " ".join(w for w in kind if w not in ("body", "l", "r")) or "object"
        base = f"the rest of the {kind}, continuing naturally, same colours and drawing style"
    extra = recipe_prompt(recipe, layer)
    return f"{base}, {extra}" if extra else base


# -- engine registry ---------------------------------------------------------------------------------
_REGISTERED = {}
_LOADED = False
PLUGIN_DIR = Path(__file__).resolve().parent / "fill_engines"


def register(name, *, refine, licence, needs=None, requires_recipe=False, notes=None):
    """Add a fill engine from another module."""
    if name in ENGINES or name == "source":
        raise ValueError(f"{name} is a built-in fill engine")
    if not callable(refine) or not isinstance(licence, dict) or not licence.get("license"):
        raise ValueError("register needs a refine function and a licence row with 'license'")
    _REGISTERED[name] = {"refine": refine, "licence": dict(licence), "needs": needs,
                         "requires_recipe": bool(requires_recipe), "notes": notes}


def _load_plugins():
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    if not PLUGIN_DIR.is_dir():
        return
    import importlib

    for path in sorted(PLUGIN_DIR.glob("*.py")):
        if path.stem != "__init__":
            importlib.import_module(f"fill_engines.{path.stem}")


def registered():
    _load_plugins()
    return dict(_REGISTERED)


def engines():
    """Built-in engines, then registered ones."""
    return ENGINES + tuple(registered())


def licence(engine):
    eng = normalize_engine(engine)
    return dict(LICENCE[eng]) if eng in LICENCE else dict(registered()[eng]["licence"])


def needs(engine, step=None):
    """Broker group for an engine's model steps."""
    eng = normalize_engine(engine)
    if eng == "cpu":
        return {"group": "cpu"}
    if eng == "shared":
        recipe = (step or {}).get("recipe") or {}
        fam = str(recipe.get("family") or "").lower()
        if fam in ("sdxl", "flux") and recipe.get("checkpoint") and not recipe.get("stand_in", False):
            return {"group": f"comfy/{fam}"}
        return {"group": "comfy/klein"}
    hook = registered()[eng]["needs"]
    group = hook(step or {}) if hook else None
    if group is None:
        return {"group": "comfy"}
    return group if isinstance(group, dict) else {"group": str(group)}


def engine_rows():
    """Engine table rows (licence and notes) for registered engines, for describe."""
    return {name: {k: v for k, v in {**row["licence"], "notes": row["notes"],
                                     "requires_recipe": row["requires_recipe"] or None}.items() if v is not None}
            for name, row in registered().items()}


def recipe_prompt(recipe, layer=None):
    """The recipe's text for one layer: its name, then its role, then `*`; a plain string applies to all."""
    text = (recipe or {}).get("prompt")
    if isinstance(text, dict):
        keys = ([layer.name, layer.role] if layer is not None else []) + ["*"]
        text = next((text[k] for k in keys if text.get(k)), None)
    return text.strip() if isinstance(text, str) and text.strip() else None


def check_recipe(recipe, engine=None):
    """None when `recipe` can condition the fill, else the reason (plan-time check)."""
    if recipe is None:
        return None
    if not isinstance(recipe, dict):
        return "recipe must be an object"
    unknown = sorted(set(recipe) - set(RECIPE_KEYS))
    if unknown:
        return f"recipe has unknown keys {unknown}; allowed: {list(RECIPE_KEYS)}"
    raw_eng = recipe.get("engine") or engine
    if raw_eng in REMOVED_ENGINES:
        return REMOVED_ENGINES[raw_eng]
    eng = "shared" if raw_eng == "source" else raw_eng
    if eng == "cpu" or eng not in engines():
        return f"a recipe needs a model fill engine ({', '.join(engines()[1:])})"
    if raw_eng == "source" and not (recipe.get("family") and recipe.get("checkpoint") and isinstance(recipe.get("parts"), dict)):
        return ("engine 'source' reads generation settings from the picture or the settings file (or a full "
                "source_recipe.from_image object with family, checkpoint and parts); pass the metadata file as settings")
    text = recipe.get("prompt")
    if text is not None and not (isinstance(text, str) or
                                 (isinstance(text, dict) and all(isinstance(v, str) for v in text.values()))):
        return "recipe prompt must be text or a map of layer name or role to text"
    loras = recipe.get("loras") or []
    if not isinstance(loras, list) or not all(isinstance(x, dict) and isinstance(_lora_file(x), str) for x in loras):
        return "recipe loras must be a list of {\"file\": NAME, \"weight\": W}"
    if any(not isinstance(x.get("weight", 1.0), (int, float)) for x in loras):
        return "recipe LoRA weights must be numbers"
    for key in ("seed", "steps"):
        if recipe.get(key) is not None and not isinstance(recipe[key], int):
            return f"recipe {key} must be an integer"
    if recipe.get("image_engine") is not None and recipe["image_engine"] not in IMAGE_ENGINES:
        return f"recipe image_engine must be one of {list(IMAGE_ENGINES)}"
    size = recipe.get("size")
    if size is not None and not (isinstance(size, list) and len(size) == 2
                                 and all(isinstance(v, int) and not isinstance(v, bool) and 64 <= v <= 8192
                                         for v in size)):
        return "recipe size must be [width, height] integers from 64 to 8192"
    return None


def _lora_file(item):
    return item.get("file", item.get("name"))


def recipe_loras(recipe):
    """The recipe's LoRA stack as repaint `loras` ({file, weight}); `name` is accepted for `file`."""
    return [{"file": _lora_file(x), "weight": float(x.get("weight", 1.0))} for x in (recipe or {}).get("loras") or []]


def engine_for(engine, recipe=None):
    chosen = (recipe or {}).get("engine") or engine
    return normalize_engine(chosen)


def _context(ls, name):
    """Opaque RGB of the normal layers up to and including `name` (everything above removed)."""
    from copy import copy
    import numpy as np

    sub = copy(ls)
    sub.layers = [copy(layer) for layer in ls.layers]
    above = False
    for layer in sub.ordered():
        if above or layer.blend != "normal":
            layer.visible = False
        above = above or layer.name == name
    rgba = sub.composite().astype(np.float64)
    a = rgba[..., 3:4] / 255.0
    return np.rint(rgba[..., :3] * a + 128.0 * (1 - a)).astype(np.uint8)


def _stage(code_root):
    root = Path(code_root) / "data/artpipe/tmp/layer_fill_model" / f"{os.getpid()}-{os.urandom(3).hex()}"
    root.mkdir(parents=True)
    return root


def _run(steps, seed):
    """Default runner: Artpipe runs of at most MAX_STEPS steps at bench priority (needs the shared ComfyUI)."""
    import leased_run
    import main as art_main
    import paths as art_paths

    reports, out = {}, {}
    for offset in range(0, len(steps), MAX_STEPS):
        res = leased_run.run(art_main, {"seed": int(seed), "steps": steps[offset:offset + MAX_STEPS]})
        rel = res.get("manifest")
        if not rel:
            raise RuntimeError(f"model fill run failed: {str(res.get('error') or res)[:300]}")
        manifest = art_paths.runtime_home / rel
        if not manifest.is_file():
            manifest = art_paths.code_root / rel
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        for st in doc.get("steps", []):
            reports[st["id"]] = st
            out[st["id"]] = manifest.parent / st["id"]
    return reports, out


def step_key(step):
    """Identity of a model step: its fields with files replaced by their content digests (stable across runs)."""
    import hashlib

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    doc = {k: v for k, v in step.items() if k not in ("id", "input", "mask", "graph", "files", "control", "references")}
    for key in ("input", "mask", "control"):
        if step.get(key):
            doc[key] = digest(step[key])
    if step.get("references"):
        doc["references"] = [digest(f) for f in step["references"]]
    if step.get("graph"):
        graph = json.loads(Path(step["graph"]).read_text(encoding="utf-8-sig"))
        for node in graph.values():
            if node.get("class_type") == "LoadImage":
                node["inputs"].pop("image", None)
        doc["graph"] = graph
    doc["files"] = [digest(f) for f in step.get("files") or []]
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:20]


def cached_runner(runner, cache):
    """Wrap a runner so each step's output folder is kept under `cache/KEY/` and reused."""
    import shutil

    def run(steps, seed):
        cache.mkdir(parents=True, exist_ok=True)
        keys = {st["id"]: step_key(st) for st in steps}
        from owned_paths import destination, unlinked, unused
        unlinked(cache)
        for key in set(keys.values()):
            if not destination(cache, Path(key) / "ok").is_file():
                unused(cache / key)
        todo = [st for st in steps if not (cache / keys[st["id"]] / "ok").is_file()]
        reports, dirs = runner(todo, seed) if todo else ({}, {})
        for st in todo:
            sid, rep = st["id"], reports.get(st["id"], {})
            if rep.get("state") == "ok" and dirs.get(sid) and Path(dirs[sid]).is_dir():
                slot = cache / keys[sid]
                if (slot / "ok").is_file():    # identical steps can share the same key
                    continue
                shutil.copytree(dirs[sid], slot)
                with (slot / "ok").open("x", encoding="utf-8") as mark:
                    mark.write(sid)
        out_r, out_d = {}, {}
        for st in steps:
            slot = cache / keys[st["id"]]
            if (slot / "ok").is_file():
                out_r[st["id"]], out_d[st["id"]] = {"state": "ok", "cached": True}, slot
            else:
                out_r[st["id"]] = reports.get(st["id"], {"state": "error", "error": "not run"})
        return out_r, out_d
    return run


def render_runner(dest, render, passes=MAX_PASSES, seconds=MAX_SECONDS):
    """Runner for use inside a capability's run(): repaint, image/edit, or pinned comfygraph on the capability's
    broker ticket.
    No pass starts after `passes` or `seconds` of card time (`render.card_seconds()`, waits not counted): one picture must
    not hold the card; the rest keeps the CPU fill. After a cancelled pass none is sent either: the rest is reported as `stopped`."""
    spent, card = {"passes": 0, "seconds": 0.0}, getattr(render, "card_seconds", None) or (lambda: 0.0)

    def run(steps, seed):
        from contextlib import nullcontext
        import shutil
        import broker_runner
        import model_registry
        import paths as art_paths
        import repaint
        import source_recipe
        import steer
        import step_measure
        import supplied_graph as sg
        import visual

        def pinned_render(graph):
            _, problems = sg.pinned(sg.models(graph), [*model_registry.load_locks(), *source_recipe.fetched_pins()])
            if problems:
                raise ValueError(f"unpinned weights: {[p['file'] for p in problems]}")
            return render(graph)

        obs = step_measure.current.get()
        lease = step_measure.run_lease(obs) if obs is not None else None
        follow = set()
        if lease and len(steps) > 1:
            follow = set(broker_runner.followers(steps, steer.backend))
            for i in range(len(steps) - 1):
                if steps[i].get("kind") == "comfygraph" and steps[i + 1].get("kind") == "comfygraph":
                    follow.add(steps[i]["id"])
        prev_followed = lease.get("followed_by") if lease else None
        keep_ctx = broker_runner.place(art_paths.runtime_home, bool(follow)) if follow else nullcontext()

        reports, dirs = {}, {}
        with keep_ctx:
            try:
                for st in steps:
                    if spent.get("stopped"):
                        reports[st["id"]] = {"id": st["id"], "state": "error", "stopped": True, "error": spent["stopped"]}
                        continue
                    if spent["passes"] >= passes or spent["seconds"] >= seconds:
                        reports[st["id"]] = {"id": st["id"], "state": "error", "limit": True, "error":
                                             f"card limit reached ({spent['passes']} passes, {spent['seconds']:.0f} s)"}
                        continue
                    if lease is not None:
                        if st["id"] in follow and spent["passes"] + 1 < passes and spent["seconds"] < seconds:
                            lease["followed_by"] = lease.get("step")
                        elif prev_followed is None:
                            lease.pop("followed_by", None)
                        else:
                            lease["followed_by"] = prev_followed
                    sub = Path(dest) / "fill_work" / st["id"]
                    sub.mkdir(parents=True, exist_ok=True)
                    try:
                        if st["kind"] == "repaint":
                            repaint.run_repaint(st, sub, lambda p: Path(p), render)
                        elif st["kind"] in ("image", "edit"):
                            image = Path(visual.visual(st, sub, lambda p: Path(p), pinned_render))
                            if image != sub / "pass-01.png":
                                shutil.copyfile(image, sub / "pass-01.png")
                        else:
                            graph = json.loads(Path(st["graph"]).read_text(encoding="utf-8-sig"))
                            for place, value in (st.get("set") or {"1.image": {"file": 0}}).items():
                                node, _, key = place.partition(".")
                                graph[node]["inputs"][key] = str(st["files"][value["file"]]) if isinstance(value, dict) else value
                            shutil.copyfile(pinned_render(graph), sub / next(iter(st.get("save") or ("layered.png",))))
                        reports[st["id"]] = {"id": st["id"], "state": "ok"}
                    except Exception as exc:  # noqa: BLE001 - one failed layer keeps its CPU fill
                        reports[st["id"]] = {"id": st["id"], "state": "error", "error": str(exc)[:300]}
                        if broker_runner.cancelled(exc):        # nothing more is sent for this picture
                            spent["stopped"] = str(exc)[:300]
                            reports[st["id"]]["stopped"] = True
                    dirs[st["id"]] = sub
                    if run._on_step is not None:
                        run._on_step(st["id"], reports[st["id"]], sub)
                    spent["passes"] += 1
                    spent["seconds"] = card()
            finally:
                if lease is not None:
                    if prev_followed is None:
                        lease.pop("followed_by", None)
                    else:
                        lease["followed_by"] = prev_followed
        return reports, dirs
    run._on_step = None
    return run


def settle(rgb, base, hole, known, reach):
    """Ease a model fill (float or uint8 HxWx3) into the smooth CPU fill `base` near the layer's own pixels: within
    `reach` px of `known` its broad colour moves to the base's, its detail stays, so no outline is left."""
    import cv2
    import numpy as np
    from scipy import ndimage

    if reach <= 0 or not hole.any() or not known.any():
        return rgb.astype(np.float32)
    f, soft = rgb.astype(np.float32), max(reach / 5.0, 1.0)
    w = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), soft)
    low = cv2.GaussianBlur(f * hole[..., None].astype(np.float32), (0, 0), soft) / np.maximum(w, 1e-6)[..., None]
    t = np.clip(1.0 - ndimage.distance_transform_edt(~known) / reach, 0.0, 1.0)
    t = (t * t * (3 - 2 * t)).astype(np.float32)[..., None]
    return np.where(hole[..., None], np.clip(f + t * (base.astype(np.float32) - low), 0, 255), f)


def _pick_image(res, source=None):
    """Take the proposed image from `layer_fill_shared.fill_behind`, materializing via `pick_candidate` when
    needed (never refusing or falling back to CPU fill because of a check number). Returns (img, eng, notes)."""
    import layer_fill_shared

    notes = []
    if res.get("image") is not None:
        return res["image"], res.get("engine") or "klein", notes
    cands = res.get("candidates") or []
    if cands:
        prop = res.get("proposal")
        chosen = next((c for c in cands if c.get("id") == prop), None) if prop else None
        if chosen is None:
            chosen = min(cands, key=lambda c: (not c.get("passed", False), c.get("score", 999.0)))
        if res.get("reason"):
            notes.append(res["reason"])
        img = chosen.get("image")
        if img is None:
            picked = layer_fill_shared.pick_candidate(res, chosen["id"], source=source)
            img = picked.get("image")
        return img, chosen.get("engine") or res.get("engine") or "klein", notes
    return None, res.get("engine") or "klein", [res.get("reason") or "no candidates rendered"]


def _shared(jobs, seed, stage, runner, recipe=None):
    """Run the one shared fill (`layer_fill_shared.fill_behind`) for scene plates and object hidden areas."""
    import numpy as np
    import layer_fill
    import layer_fill_shared
    import source_recipe

    seeds = (int(seed), int(seed) + 1)
    for j, job in enumerate(jobs):
        ls, wanted = job["layers"], job["targets"]
        if not wanted:
            continue
        subject = layer_fill.subject_layers(ls)
        scene = layer_fill.scene_layers(ls)
        cover = layer_fill.subject_cover(ls)
        scene_todo = [la for la in scene if la.name in wanted][::-1]  # top scene layer first

        # 1. Shared scene plate: remove the subject once from the picture view, then peel higher scene layers
        if scene_todo:
            src_rgb = layer_fill.picture_view(ls, scene, job["source"])
            plate_rgb = src_rgb
            plate_engine = "klein"
            plate_notes = []
            plate_error = None
            plate_view = None
            if cover.any():
                thing_name = ", ".join(layer_fill.subject_words(ls))
                res = layer_fill_shared.fill_behind(
                    src_rgb, cover, thing_name,
                    recipe=recipe, seeds=seeds, runner=runner,
                    stage=stage / f"job_{j:03d}_scene",
                )
                img, plate_engine, plate_notes = _pick_image(res, source=src_rgb)
                if img is None:
                    plate_error = plate_notes[0] if plate_notes else "shared fill failed"
                else:
                    plate_rgb = img
                    plate_view = (np.dstack([plate_rgb, np.full(cover.shape, 255, np.uint8)]), cover)
            for layer in scene_todo:
                target = wanted[layer.name]
                if plate_error:
                    job["report"][layer.name] = {"engine": plate_engine, "pixels": 0, "error": plate_error, "plate": "scene"}
                    continue
                over = np.zeros_like(target)
                for la in scene:
                    if la.z > layer.z:
                        over |= la.alpha > 0
                hidden_scene = target & over
                layer_notes = list(plate_notes)
                layer_engine = plate_engine
                if hidden_scene.mean() >= MIN_SCENE_SHARE:
                    above_words = [source_recipe.layer_word(la.name) for la in scene if la.z > layer.z]
                    above_name = ", ".join(dict.fromkeys(w for w in above_words if w)) or "foreground object"
                    res2 = layer_fill_shared.fill_behind(
                        plate_rgb, over, above_name,
                        recipe=recipe, seeds=seeds, runner=runner,
                        stage=stage / f"job_{j:03d}_scene_{layer.name}",
                    )
                    img2, eng2, notes2 = _pick_image(res2, source=plate_rgb)
                    if img2 is not None:
                        plate_rgb = img2
                        layer_engine = eng2
                        layer_notes += notes2
                        plate_view = (np.dstack([plate_rgb, np.full(over.shape, 255, np.uint8)]), over)
                    else:
                        layer_notes += notes2
                layer.rgba[target, :3] = plate_rgb[target]
                job["report"][layer.name] = {
                    "engine": layer_engine,
                    "pixels": int(target.sum()),
                    "plate": "scene",
                    **({"view": plate_view} if plate_view is not None else {}),
                    **({"notes": layer_notes} if layer_notes else {}),
                }

        # 2. Subject / object layers hidden under other layers
        for name in wanted:
            if name not in subject:
                continue
            target = wanted[name]
            ctx = _context(ls, name)
            thing_name = source_recipe.layer_word(name) or "occluder"
            res = layer_fill_shared.fill_behind(
                ctx, target, thing_name,
                recipe=recipe, seeds=seeds, runner=runner,
                stage=stage / f"job_{j:03d}_obj_{name}",
            )
            img, eng, notes = _pick_image(res, source=ctx)
            if img is None:
                job["report"][name] = {"engine": eng, "pixels": 0, "error": notes[0] if notes else "shared fill failed"}
                continue
            ls.get(name).rgba[target, :3] = img[target]
            job["report"][name] = {
                "engine": eng,
                "pixels": int(target.sum()),
                **({"notes": notes} if notes else {}),
            }


class _LayerBackup:
    """Lossless RGBA snapshot of layers; spills to uncompressed .npy files above SPILL_BYTES while waiting."""

    SPILL_BYTES = 32 * 1024 * 1024

    def __init__(self, jobs, indices, root):
        import shutil
        import numpy as np

        self._root = Path(root)
        self._mem = {}
        self._disk = {}
        total = sum(la.rgba.nbytes for j in indices for la in jobs[j]["layers"].layers)
        if total > self.SPILL_BYTES:
            self._root.mkdir(parents=True)
            try:
                for j in indices:
                    for k, la in enumerate(jobs[j]["layers"].layers):
                        path = self._root / f"{j}_{k}.npy"
                        np.save(path, la.rgba)
                        self._disk[j, la.name] = path
            except BaseException:
                shutil.rmtree(self._root, ignore_errors=True)
                raise
        else:
            for j in indices:
                for la in jobs[j]["layers"].layers:
                    self._mem[j, la.name] = la.rgba.copy()

    def get(self, j, name):
        import numpy as np

        if (j, name) in self._mem:
            return self._mem[j, name]
        return np.load(self._disk[j, name])

    def restore_job(self, j, layers):
        import numpy as np

        for la in layers:
            saved = self.get(j, la.name)
            if not np.array_equal(la.rgba, saved):
                la.rgba[...] = saved

    def cleanup(self):
        import shutil

        self._mem.clear()
        if self._disk:
            shutil.rmtree(self._root, ignore_errors=True)
            self._disk.clear()


def refine(jobs, *, engine=DEFAULT_ENGINE, seed=17, code_root=None, keep=False, runner=None, recipe=None,
           surroundings=False, _backup=None):
    """Redraw fully hidden completed pixels of each job's LayerSet in place using `cpu`, `shared`, or a
    registered engine."""
    import shutil
    import paths as art_paths

    problem = check_recipe(recipe, engine)
    if problem:
        raise ValueError(problem)
    engine = engine_for(engine, recipe)
    if recipe and recipe.get("seed") is not None:
        seed = recipe["seed"]
    if engine not in engines():
        raise ValueError(f"fill engine must be one of {list(engines())}")
    if engine in _REGISTERED and _REGISTERED[engine]["requires_recipe"] and not recipe:
        raise ValueError(f"fill engine {engine} needs a recipe")
    for job in jobs:
        job["targets"] = {n: m for n, m in targets(job["layers"]).items() if n in job.get("only", (n,))}
        job["report"] = {}
    if engine == "cpu":
        return jobs
    if engine in _REGISTERED:
        _guarded(jobs, engine, lambda: _REGISTERED[engine]["refine"](
            jobs, engine=engine, seed=seed, recipe=recipe, runner=runner, code_root=code_root, keep=keep),
            backup=_backup, code_root=code_root)
        return jobs
    stage = _stage(code_root or art_paths.code_root)
    try:
        _guarded(jobs, engine, lambda: _shared(jobs, seed, stage, runner or _run, recipe),
                 backup=_backup, stage=stage, code_root=code_root)
    finally:
        if not keep:
            shutil.rmtree(stage, ignore_errors=True)
    return jobs


def _guarded(jobs, engine, call, *, backup=None, stage=None, code_root=None):
    """Run an engine; if it raises, restore layers from backup and record the error on every target."""
    import paths as art_paths

    own_stage = _stage(code_root or art_paths.code_root) if backup is None and stage is None else None
    own_backup = None
    try:
        if backup is None:
            own_backup = _LayerBackup(jobs, range(len(jobs)), (stage or own_stage) / "before")
        try:
            call()
        except BaseException as exc:
            store, ids = backup if backup is not None else (own_backup, range(len(jobs)))
            for job, j in zip(jobs, ids):
                store.restore_job(j, job["layers"].layers)
                for name in job["targets"]:
                    job["report"][name] = {"engine": engine, "pixels": 0, "error": f"{type(exc).__name__}: {exc}"[:300]}
            if not isinstance(exc, Exception):
                raise
    finally:
        if own_backup is not None:
            own_backup.cleanup()
        if own_stage is not None:
            import shutil

            shutil.rmtree(own_stage, ignore_errors=True)


def attempts(engine, seed=17, recipe=None, retry=RETRY):
    """Single pass plan for the chosen fill engine (layer_fill_check is notes-only; no automatic retries)."""
    first = engine_for(engine, recipe)
    if recipe and recipe.get("seed") is not None:
        seed = recipe["seed"]
    return [{"attempt": "first", "engine": first, "seed": int(seed), "recipe": recipe, "surroundings": False}]


class EngineFailed(RuntimeError):
    """The chosen engine gave no drawing at all."""


def crashed(reports, left=None):
    """Stop when the chosen engine itself failed: another method would pass for its result."""
    for report, names in zip(reports, left or reports):
        for name in sorted(names):
            tried = report[name].get("tried") or []
            if tried and all(t["why"] == ["engine_error"] for t in tried):
                raise EngineFailed(f"the fill engine {tried[-1]['engine']} failed at {name}: {tried[-1].get('error')}")


def guarded(jobs, *, engine=DEFAULT_ENGINE, seed=17, recipe=None, runner=None, code_root=None, check="look",
            retry=RETRY, look=None):
    """Run `refine` once and record advisory facts and notes from `layer_fill_check`.

    Never refuses a model fill or falls back to the grey CPU fill because of a measured number. Only an engine
    error (no drawing rendered) raises `EngineFailed`.
    """
    import shutil
    import layer_fill
    import layer_fill_check
    import paths as art_paths

    if check not in CHECKS:
        raise ValueError(f"check must be one of {list(CHECKS)}")
    problem = check_recipe(recipe, engine)
    if problem:
        raise ValueError(problem)
    chosen = engine_for(engine, recipe)
    if check == "off" or chosen == "cpu":
        refine(jobs, engine=chosen, seed=seed, recipe=recipe, runner=runner, code_root=code_root)
        crashed([{n: {"tried": [{"engine": chosen, "why": ["engine_error"], "error": row["error"]}]}
                  for n, row in job["report"].items() if row.get("error")} for job in jobs])
        for job in jobs:
            for row in job["report"].values():
                row.pop("view", None)
                row.pop("spare", None)
        return jobs

    stage = _stage(code_root or art_paths.code_root)
    run = cached_runner(runner or _run, stage / "steps")
    subjects = [layer_fill.subject_layers(job["layers"]) for job in jobs]
    try:
        refine(jobs, engine=chosen, seed=seed, recipe=recipe, runner=run, code_root=code_root)
        fills, shown, seen = {}, [{} for _ in jobs], {}
        for j, job in enumerate(jobs):
            for name in sorted(job.get("targets") or ()):
                row = job["report"].get(name, {})
                view = row.pop("view", None)
                row.pop("spare", None)
                if row.get("error") or not row.get("pixels"):
                    continue
                if view is not None:
                    if id(view) not in seen:
                        facts = layer_fill_check.scene_facts(*view, job["source"], True)
                        seen[id(view)] = facts, view
                        fills[j, name] = (*view, facts)
                    shown[j][name] = seen[id(view)][0]
                else:
                    rgba, hole = job["layers"].get(name).rgba, job["targets"][name]
                    facts = layer_fill_check.measure(rgba, hole, job["source"])
                    if name not in subjects[j]:
                        facts["scene"] = True
                    fills[j, name] = (rgba, hole, facts)
                    shown[j][name] = facts
        if check == "look" and fills:
            try:
                (look or layer_fill_check.look)(fills, stage / "look0")
            except Exception as exc:  # noqa: BLE001 - pixel facts still stand without SAM 3
                for _, _, facts in fills.values():
                    facts["look_error"] = f"{type(exc).__name__}: {exc}"[:200]

        reports = []
        for j, job in enumerate(jobs):
            rep_j = {}
            for name in sorted(job.get("targets") or ()):
                row = job["report"].get(name, {})
                facts = shown[j].get(name)
                if row.get("error"):
                    err_eng = row.get("engine") or chosen
                    rep_j[name] = {
                        "used": "cpu",
                        "attempt": "first",
                        "why": ["engine_error"],
                        "tried": [{"attempt": "first", "engine": err_eng, "seed": int(seed),
                                   "why": ["engine_error"], "error": row["error"]}],
                    }
                    continue
                advisory = list(layer_fill_check.problems(facts)) if facts else []
                extra_notes = list(row.get("notes") or [])
                used_eng = row.get("engine") or chosen
                rep_j[name] = {
                    **{k: v for k, v in row.items() if k not in ("engine", "view", "spare")},
                    "used": used_eng if row.get("pixels") else "cpu",
                    "attempt": "first",
                    "why": ["ok"],
                    "notes": advisory + extra_notes,
                    "tried": [{
                        "attempt": "first",
                        "engine": used_eng,
                        "seed": int(seed),
                        "why": advisory or ["ok"],
                        **({"facts": facts} if facts else {}),
                    }],
                }
            reports.append(rep_j)
        crashed(reports)
        for job, rep_j in zip(jobs, reports):
            job.pop("only", None)
            job.pop("look", None)
            job["report"] = rep_j
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return jobs
