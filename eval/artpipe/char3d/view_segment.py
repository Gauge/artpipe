"""Element isolation: name and mask every element of a character in each view.

Backends (`--masks`):
- "sam3": official facebookresearch/sam3 text-prompted instance segmentation from sam3.safetensors.
- "vlmsam": Qwen3-VL-4B bounding boxes (+ optional point) into SAM 2.1, smaller elements winning overlaps.

  python -I eval/artpipe/char3d/view_segment.py infer --masks sam3 --map BATCH.json --ground ELEMENTS.json
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[2] / "tools/artpipe"
for _p in (HERE, TOOLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

import element_masks  # noqa: E402
from element_masks import VIEW_WORDS, figure_mask, geo_side  # noqa: E402

TYPES = ("body", "face", "hair", "garment", "accessory", "footwear", "prop")

PROMPT = """You are cataloguing the separate objects that make up the character in this image, so that each one can be built as its own 3D part.
The camera shows the character from the {view}.
List every distinct visible element:
- the body skin and the face,
- each separate hair mass (bangs, side locks, back hair, each tail or braid, buns),
- each garment (tops, skirts, trousers, sleeves, gloves, stockings),
- each accessory (neckties, ribbons, bows, hair ties, jewellery, headwear, headphones),
- each item of footwear, the left and right one separately,
- any props or foreign objects.
For each element give:
"name": a short descriptive name,
"type": one of body, face, hair, garment, accessory, footwear, prop,
"side": left, right or center, meaning the character's own left or right, not the viewer's,
"attach": the body part or element it is attached to,
"bbox_2d": [x1, y1, x2, y2] in 0-1000 image coordinates.
Answer with a JSON list only."""

GROUND_PROMPT = """The camera shows this character from the {view}.
Find each of the following elements of the character. "Left" and "right" mean the character's own left and right, not the viewer's.
{items}
For every element in the list that is visible in this image, give
{{"name": the element id exactly as listed, "type": its type, "side": its side, "bbox_2d": [x1, y1, x2, y2] in 0-1000 image coordinates, tight around the visible part, "point_2d": [x, y] in 0-1000 image coordinates, a point that lies on this element and not on anything else}}.
Elements nested in others (a braid in a tail, flowers on a tail) get their own tight box and point.
Leave out elements that are not visible. Answer with a JSON list only."""

GROUND_ONE = """The camera shows this character from the {view}.
Find only this element of the character: {eid} ({type}, {side}): {desc}.
"Left" and "right" mean the character's own left and right, not the viewer's. If it is part of a larger
element (a braid in a tail, a flower on a tail, a ruffle on a skirt), give only the part itself.
Answer with JSON only: {{"bbox_2d": [x1, y1, x2, y2], "point_2d": [x, y]}} in 0-1000 image coordinates,
the box tight around the visible part and the point on the element itself; or {{"visible": false}}."""


def ground_list(crossview, view_id):
    """(id, type, side, description) of each element an audit or inventory says this view shows."""
    data = json.loads(Path(crossview).read_text())
    rows = data["elements"] if isinstance(data, dict) else data
    out = []
    for e in rows:
        eid = e.get("element") or e.get("id")
        shows = (e.get("views") or {}).get(view_id, "")
        shows = shows.get("shows", "") if isinstance(shows, dict) else str(shows)
        if shows.lower().startswith(("absent", "hidden")):
            continue
        desc = shows if shows and not shows.lower().startswith("same") else (e.get("canonical") or e.get("name") or eid)
        desc = element_masks.clean_description(desc)
        typ = element_masks.infer_type(desc or eid, e.get("type"))
        out.append((eid, typ, e.get("side", "center"), desc))
    return out


def ground_items(crossview, view_id):
    """Prompt lines for one view from a cross-view audit or inventory file."""
    return "\n".join(f"- {eid} ({typ}, {side}): {desc}" for eid, typ, side, desc in ground_list(crossview, view_id))


def parse_json(text):
    text = text.strip()
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    raw = m.group(0)
    for attempt in (raw, re.sub(r",\s*([\]}])", r"\1", raw)):
        try:
            data = json.loads(attempt)
            return [d for d in data if isinstance(d, dict)]
        except json.JSONDecodeError:
            continue
    out = []
    for obj in re.findall(r"\{[^{}]*\}", raw):
        try:
            out.append(json.loads(obj))
        except json.JSONDecodeError:
            pass
    return out


def vlm_inventory(images, views, model_dir_path, device, max_new_tokens=1400, prompts=None, each=None):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_dir_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir_path, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device).eval()
    results = []
    for k, (path, view) in enumerate(zip(images, views)):
        image = Image.open(path).convert("RGB")
        if each and each[k] is not None:
            els = []
            for eid, typ, side, desc in each[k]:
                q = GROUND_ONE.format(view=view, eid=eid, type=typ, side=side, desc=desc)
                messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": q}]}]
                batch = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
                ).to(device)
                with torch.inference_mode():
                    out = model.generate(**batch, max_new_tokens=80, do_sample=False)
                ans = processor.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True)
                m = re.search(r"\{.*\}", ans, re.S)
                try:
                    d = json.loads(m.group(0)) if m else {}
                except json.JSONDecodeError:
                    d = {}
                if isinstance(d, dict) and d.get("bbox_2d"):
                    els.append({"name": eid, "type": typ, "side": side, "bbox_2d": d["bbox_2d"],
                                "point_2d": d.get("point_2d"), "raw": ans})
            results.append({"image": str(path), "view": view, "raw": "", "elements": els})
            continue
        text = prompts[k] if prompts and prompts[k] else PROMPT.format(view=view)
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
        batch = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        text = processor.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        results.append({"image": str(path), "view": view, "raw": text, "elements": parse_json(text)})
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def pick_mask(cands, box, point):
    """Of SAM's candidate masks, the one whose extent best fits the prompt box and that holds the point."""
    best, score = cands[0], -1.0
    for c in cands:
        if not c.any():
            continue
        if point is not None and not c[int(min(point[1], c.shape[0] - 1)), int(min(point[0], c.shape[1] - 1))]:
            continue
        ys, xs = np.nonzero(c)
        mb = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        ix = max(0, min(mb[2], box[2]) - max(mb[0], box[0])) * max(0, min(mb[3], box[3]) - max(mb[1], box[1]))
        union = (mb[2] - mb[0]) * (mb[3] - mb[1]) + (box[2] - box[0]) * (box[3] - box[1]) - ix
        if ix / max(union, 1) > score:
            best, score = c, ix / max(union, 1)
    return best


def sam_masks(results, model_dir_path, device, select=False):
    import torch
    from transformers import Sam2Model, Sam2Processor

    processor = Sam2Processor.from_pretrained(model_dir_path)
    model = Sam2Model.from_pretrained(model_dir_path).to(device).eval()
    for res in results:
        image = Image.open(res["image"]).convert("RGB")
        w, h = image.size
        boxes = []
        for el in res["elements"]:
            b = el.get("bbox_2d")
            if not (isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b)):
                el["mask"] = None
                continue
            x1, y1, x2, y2 = (b[0] * w / 1000, b[1] * h / 1000, b[2] * w / 1000, b[3] * h / 1000)
            box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            pt = el.get("point_2d")
            ok = isinstance(pt, list) and len(pt) == 2 and all(isinstance(x, (int, float)) for x in pt)
            pt = [pt[0] * w / 1000, pt[1] * h / 1000] if ok else None
            if pt and not (box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]):
                pt = None
            boxes.append((el, box, pt))
        masks = {}
        for with_pt in (False, True):
            group = [(k, b) for k, b in enumerate(boxes) if (b[2] is not None) == with_pt]
            for i in range(0, len(group), 16):
                chunk = group[i:i + 16]
                kw = {"input_boxes": [[b[1] for _, b in chunk]]}
                if with_pt:
                    kw |= {"input_points": [[[b[2]] for _, b in chunk]], "input_labels": [[[1] for _ in chunk]]}
                inputs = processor(images=image, return_tensors="pt", **kw).to(device)
                with torch.inference_mode():
                    out = model(**inputs, multimask_output=select)
                m = processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
                for j, (k, b) in enumerate(chunk):
                    cands = [m[j, c].numpy() > 0 for c in range(m.shape[1])]
                    masks[k] = pick_mask(cands, b[1], b[2]) if select else cands[0]
        res["_masks"] = [(b[0], masks[k]) for k, b in enumerate(boxes)]
    del model
    return results


def write_results(results, out):
    for res in results:
        out_dir = Path(res.pop("_out", out))
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = res.pop("_stem", None) or Path(res["image"]).stem
        rgba = np.array(Image.open(res["image"]).convert("RGBA"))
        fg = figure_mask(rgba)
        items = res.pop("_masks", [])
        order = sorted(range(len(items)), key=lambda k: items[k][1].sum(), reverse=True)
        label = np.zeros(rgba.shape[:2], np.uint8)
        for k in order:
            label[items[k][1] & fg] = k + 1
        for k, (el, m) in enumerate(items):
            el["id"] = k + 1
            el["mask"] = f"{stem}_mask{k + 1:02d}.png"
            own = label == k + 1
            if own.sum() < 0.15 * max((m & fg).sum(), 1):
                own, el["overlapped"] = m & fg, True
            Image.fromarray((own * 255).astype(np.uint8)).save(out_dir / el["mask"])
        Image.fromarray(label).save(out_dir / f"{stem}_labels.png")
        (out_dir / f"{stem}_inventory.json").write_text(json.dumps(res, indent=1))


def model_dir(canon, name):
    """The first copy whose weight files are all present: staged copy, then runtime home."""
    dev = os.environ.get("ARTPIPE_DEV_ROOT")
    roots = [Path(dev), canon] if dev else [canon]
    for root in roots:
        d = root / "models" / name
        index = d / "model.safetensors.index.json"
        if index.exists():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if all((d / s).exists() for s in shards):
                return d
        elif (d / "model.safetensors").exists():
            return d
    raise FileNotFoundError(f"No complete copy of {name} under models/ in {roots}; set ARTPIPE_DEV_ROOT to add a staged copy")


def make_room(need_mib, timeout=90):
    element_masks._make_room(need_mib, timeout=timeout)


def _parse_yaw(v_raw: str) -> float:
    s = str(v_raw).strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return float(s) % 360.0
    for deg, words in VIEW_WORDS.items():
        if s.lower() == words.lower() or s.lower() == words.split("(")[0].strip().lower():
            return float(deg)
    return 0.0


def cmd_infer(args):
    chosen = os.environ.get("ARTPIPE_CANONICAL") or os.environ.get("ARTPIPE_HOME")
    if not chosen:
        raise SystemExit("Set ARTPIPE_CANONICAL or ARTPIPE_HOME to the runtime checkout")
    canon = Path(chosen)
    os.environ.setdefault("ARTPIPE_HOME", str(canon))
    if args.map:
        batch = json.loads(Path(args.map).read_text())
        images, raw_views = [b["image"] for b in batch], [str(b["view"]) for b in batch]
    else:
        images = args.images
        raw_views = args.view * len(images) if len(args.view) == 1 else args.view
        batch = [{} for _ in images]
    if len(raw_views) != len(images):
        raise SystemExit("give one --view or one per image")
    yaws = [_parse_yaw(v) for v in raw_views]
    views = [VIEW_WORDS.get(int(v), v) if v.isdigit() else v for v in raw_views]

    if args.masks == "sam3":
        ids = [b.get("stem") or args.ground_view or Path(img).stem for b, img in zip(batch, images)]
        if args.ground:
            per_view_els = [
                [{"id": eid, "type": typ, "side": side, "desc": desc} for eid, typ, side, desc in ground_list(args.ground, vid)]
                for vid in ids
            ]
        else:
            # Free-listing fallback: VLM names visible elements first, then SAM 3 masks them by phrase.
            from contextlib import nullcontext
            from broker_runner import gpu
            import torch  # noqa: F401
            job = {"model": "qwen3-vl-4b-instruct", "transient": True, "resources": {"vram_mib": 9600, "estimated": True}}
            with gpu(job, int(args.priority), None) if args.device == "cuda" else nullcontext():
                if args.device == "cuda":
                    make_room(9600)
                listed = vlm_inventory(images, views, model_dir(canon, "qwen3-vl-4b-instruct"), args.device)
            per_view_els = [
                [{"id": el.get("name", f"element_{j}"), "type": el.get("type", ""), "side": el.get("side", "center"),
                  "desc": el.get("name", "")} for j, el in enumerate(r["elements"]) if el.get("name")]
                for r in listed
            ]
        sam3_batch = [
            {
                "image": img,
                "view": vw,
                "yaw": yw,
                "out": str(b.get("out", args.out or ".")),
                "stem": b.get("stem") or Path(img).stem,
                "elements": els,
            }
            for img, vw, yw, b, els in zip(images, views, yaws, batch, per_view_els)
        ]
        element_masks.run_sam3_batch(
            sam3_batch,
            threshold=args.threshold,
            min_threshold=args.min_threshold,
            device=args.device,
            priority=args.priority,
            weights=args.sam3_weights,
            code_dir=args.sam3_code,
        )
        print(args.out or ".")
        return 0

    prompts, each = None, None
    if args.ground:
        ids = [b.get("stem") or args.ground_view for b in batch]
        prompts = [GROUND_PROMPT.format(view=v, items=ground_items(args.ground, i)) for v, i in zip(views, ids)]
        each = [ground_list(args.ground, i) for i in ids] if args.ground_each else None
        args.max_new_tokens = max(1400, 80 * max(p.count("\n- ") for p in prompts) + 300)
    device = args.device
    from contextlib import nullcontext
    from broker_runner import gpu
    import torch  # noqa: F401
    import transformers  # noqa: F401
    from transformers import Qwen3VLForConditionalGeneration, Sam2Model  # noqa: F401

    job = {"model": "qwen3-vl-4b-instruct", "transient": True, "resources": {"vram_mib": 10400, "estimated": True}}
    with gpu(job, int(args.priority), None) if device == "cuda" else nullcontext():
        if device == "cuda":
            make_room(10400)
        results = vlm_inventory(
            images, views, model_dir(canon, "qwen3-vl-4b-instruct"), device,
            max_new_tokens=getattr(args, "max_new_tokens", 1400), prompts=prompts, each=each,
        )
        results = sam_masks(results, model_dir(canon, "sam2.1-hiera-small"), device, select=args.sam_select)
    for res, b in zip(results, batch):
        res["backend"] = "vlmsam"
        res["_out"], res["_stem"] = b.get("out", args.out), b.get("stem")
    write_results(results, Path(args.out or "."))
    print(args.out)
    return 0


def boundary_f(a, b, tol=2):
    import importlib.util
    spec = importlib.util.spec_from_file_location("_artpipe_segment", TOOLS / "segment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.boundary_f_score(a, b, tol=tol)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--out")
    i.add_argument("--view", nargs="+", default=[], help="yaw degrees or words, one or one per image")
    i.add_argument("--map", help="JSON list of {image, view, out, stem} instead of images")
    i.add_argument("--masks", choices=element_masks.BACKENDS, default=element_masks.DEFAULT_BACKEND,
                   help=f"element mask backend (default: {element_masks.DEFAULT_BACKEND})")
    i.add_argument("--threshold", type=float, default=element_masks.DEFAULT_THRESHOLD,
                   help="SAM 3 confidence threshold (0..1]")
    i.add_argument("--min-threshold", type=float, default=element_masks.DEFAULT_MIN_THRESHOLD,
                   help="SAM 3 fallback confidence threshold when no phrase reaches --threshold")
    i.add_argument("--priority", type=int, default=element_masks.DEFAULT_PRIORITY,
                   help="broker GPU queue priority")
    i.add_argument("--sam3-weights", help="explicit path to sam3.safetensors")
    i.add_argument("--sam3-code", help="explicit path to facebookresearch/sam3 directory")
    i.add_argument("--device", default="cuda")
    i.add_argument("--ground", help="cross-view audit or inventory JSON: locate its elements instead of listing freely")
    i.add_argument("--ground-each", action="store_true", help="with --ground (vlmsam): one query per element")
    i.add_argument("--sam-select", action="store_true", help="with vlmsam: pick among SAM 2's three masks by box fit")
    i.add_argument("--ground-view", help="view id in --ground for plain image arguments (maps use each stem)")
    i.add_argument("images", nargs="*")
    args = ap.parse_args(argv)
    return {"infer": cmd_infer}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
