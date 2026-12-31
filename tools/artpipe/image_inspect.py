"""CLI entry point for `./art inspect`: non-visual image inspection and candidate ranking.

Top-level imports stay stdlib-only so CLI discovery, `--list`, and `./art check` load immediately.
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "artpipe.inspect/1"


def list_checks() -> dict:
    import fastdiag
    import inspect_checks

    from user_extensions import inventory
    extensions, issues = inventory("checks")
    result = {
        "ok": True,
        "schema": SCHEMA,
        "checks": {**inspect_checks.CATALOG, **{
            "user:" + name: {"what": ext.manifest["measure"], "requires": ext.manifest["inputs"],
                             "cost": ext.manifest["cost"], "limits": ext.manifest["limits"],
                             "default": False, "advisory": True, "origin": "user", "validated": False}
            for name, ext in extensions.items()}},
        "reliability_corpus": inspect_checks.RELIABILITY_CORPUS,
        "regions": ["figure", "head", "face", "torso", "l_hand", "r_hand", "lower", "feet"],
        "diag_groups": fastdiag.catalogue(),
        "diag_default": fastdiag.DEFAULT_GROUPS,
    }
    if issues:
        result["problems"] = issues
    return result


def describe() -> dict:
    info = list_checks()
    return {
        **info,
        "usage": "./art inspect [IMAGE ...] [--image IMAGE ...] [--batch ITEMS.json] [--list] [--ref IMAGE] "
                 "[--brief DIR|JSON] [--checks NAME[,NAME...] ...] [--crop x0,y0,x1,y1|REGION] [--yaw DEG] "
                 "[--pose TEXT] [--mask PNG] [--anchor YAW=PNG ...] [--items ITEM[,ITEM...] ...] "
                 "[--prompt TEXT] [--ask QUESTION] [--vision] [--vision-mode MODE] [--short] [--device cpu|cuda] "
                 "[--diag [GROUP[,GROUP...]]] [--style STYLE] [--settings JSON|FILE] [--init IMAGE]",
        "diag": "--diag runs CPU-only fast diagnostics to rule out functionally broken images, not to judge quality. "
                "Default groups load no model. Per metric: the value, the normal range of liked reference images "
                "(run without --style by default; a declared style selects a narrower row), and the settings it is "
                "associated with. Nothing passes or fails.",
    }


def add_parser(sub) -> None:
    p = sub.add_parser("inspect", help="inspect or rank images via measured text answers (never returns images)")
    p.add_argument("images", nargs="*", metavar="IMAGE", help="one or more image files (2+ ranks candidates)")
    p.add_argument("--image", dest="extra_images", action="append", default=[], metavar="IMAGE",
                   help="alias for positional IMAGE (repeatable)")
    p.add_argument("--batch", metavar="JSON",
                   help="JSON file (list or {items|cases|slots:[...]}) of inspection entries sharing one model load")
    p.add_argument("--list", action="store_true", dest="list_checks",
                   help="list every check with what it answers, output fields, CPU/GPU cost, and reliability")
    p.add_argument("--ref", help="reference image (e.g. approved front view or before-edit image)")
    p.add_argument("--brief", help="character brief directory or brief.json path")
    p.add_argument("--checks", nargs="+", default=[], metavar="CHECK",
                   help="comma- or space-separated check names (or 'fast', 'all'); omit for automatic selection")
    p.add_argument("--crop", help="normalised box x0,y0,x1,y1 (0..1), pixel box, or named region (head,face,torso,l_hand,r_hand,lower,feet)")
    p.add_argument("--crop-ref", action="store_true", help="apply the same --crop to --ref as well")
    p.add_argument("--yaw", type=float, help="expected turntable yaw in degrees (0=front, 90=left-side, 180=back, 270=right-side)")
    p.add_argument("--pose", help="requested pose note (e.g. 'A-pose' or 'T-pose')")
    p.add_argument("--mask", help="optional edit/paste mask PNG for masked seam/leak checks")
    p.add_argument("--anchor", action="append", default=[], metavar="YAW=IMAGE",
                   help="accepted neighbour view for back three-quarter lean check (repeatable)")
    p.add_argument("--items", nargs="+", default=[], metavar="ITEM",
                   help="comma- or space-separated item names to locate and colour-check with SAM 3")
    p.add_argument("--prompt", help="optional text prompt for SigLIP / lookreview scoring and the --diag prompt group")
    p.add_argument("--ask", help="optional counted last-resort VLM question (vlm_client)")
    from visual_review import MODES
    from picture_gate import MODE as GATE
    p.add_argument("--vision", action="store_true", help="review whole images with the configured vision endpoint")
    p.add_argument("--vision-mode", choices=(*MODES, GATE),
                   help="whole-image review mode (default accurate); implies --vision. "
                        "gate asks one short question; its answer is an unproven hint")
    p.add_argument("--short", action="store_true", help="return only pass/fail verdicts, failures, reasons, and candidate ranks")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="device for embedding/model checks (default cpu)")
    p.add_argument("--out", help="optional path to also write the JSON report")
    p.add_argument("--diag", nargs="*", metavar="GROUP",
                   help="fast CPU diagnostics only (comma- or space-separated groups, or 'all'; bare --diag runs the defaults)")
    p.add_argument("--style", help="optional declared style for --diag ranges (default: none; e.g. pixel_art, line_art, photoreal)")
    p.add_argument("--settings", metavar="JSON|FILE",
                   help="generation settings for --diag (steps, cfg, sampler, scheduler, denoise, width, height, engine, model, vae)")
    p.add_argument("--init", metavar="IMAGE", help="input image of an img2img or edit step, for --diag group 'input'")


def _settings(spec):
    if not spec:
        return None
    text = spec.strip()
    if not text.startswith("{"):
        p = Path(text).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Settings file not found: {spec}")
        text = p.read_text(encoding="utf-8-sig")
    doc = json.loads(text)
    if not isinstance(doc, dict):
        raise ValueError("--settings must be a JSON object")
    return doc


def _write(res, out):
    if out:
        out_p = Path(out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


def diag(args, images) -> dict:
    import fastdiag

    if args.init and not Path(args.init).expanduser().is_file():
        raise FileNotFoundError(f"Init image not found: {args.init}")
    settings = _settings(args.settings) or {}
    if args.prompt:
        settings["prompt"] = args.prompt
    res = fastdiag.diagnose(
        [str(Path(p).expanduser()) for p in images],
        args.diag or None,
        style=args.style,
        settings=settings,
        init=str(Path(args.init).expanduser()) if args.init else None,
    )
    return {"ok": True, "schema": SCHEMA, **{k: v for k, v in res.items() if k != "ok"}}


UNSEEN = "Nobody has looked at this picture. Look at it yourself, or say in your report that it was not viewed."


def dispatch(args) -> dict:
    try:
        res = inspect(args)
        for row in res.get("results") or [res]:
            look = row.get("vision") or row.get("checks", {}).get("vision") if isinstance(row, dict) else None
            if isinstance(look, dict) and look.get("ok") is False:     # the checker did not answer, which is no verdict on the picture
                row["unseen"] = UNSEEN
        return res
    except (ValueError, FileNotFoundError):
        raise       # a wrong command, not a missing look
    except Exception as exc:
        if getattr(args, "vision", False) or getattr(args, "vision_mode", None) or getattr(args, "ask", None):
            exc.unseen = UNSEEN
        raise


def inspect(args) -> dict:
    vision_mode = getattr(args, "vision_mode", None)
    vision = getattr(args, "vision", False) or vision_mode is not None
    if vision and (args.batch or args.diag is not None or args.crop):
        raise ValueError("--vision reviews full images. Pass IMAGE paths without --batch, --diag or --crop.")
    if args.list_checks:
        res = list_checks()
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return res
    if args.batch:
        batch_p = Path(args.batch).expanduser()
        if not batch_p.is_file():
            raise FileNotFoundError(f"Batch JSON not found: {args.batch}")
        import inspect_checks

        doc = json.loads(batch_p.read_text(encoding="utf-8-sig"))
        res = inspect_checks.inspect_batch(
            doc,
            default_ref=str(Path(args.ref).expanduser()) if args.ref else None,
            default_brief=str(Path(args.brief).expanduser()) if args.brief else None,
            default_checks=args.checks or None,
            short=args.short,
            device=args.device,
        )
        if args.out:
            out_p = Path(args.out).expanduser()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return res

    all_images = [*(args.images or []), *(getattr(args, "extra_images", None) or [])]
    if not all_images:
        raise ValueError("Supply at least one IMAGE path, or pass --list to list available checks")
    for p in all_images:
        if not Path(p).expanduser().is_file():
            raise FileNotFoundError(f"Image not found: {p}")
    if getattr(args, "diag", None) is not None:
        return _write(diag(args, all_images), args.out)
    if vision_mode == "gate":
        import picture_gate

        return _write(picture_gate.inspect([str(Path(p).expanduser()) for p in all_images]), args.out)
    if args.ref and not Path(args.ref).expanduser().is_file():
        raise FileNotFoundError(f"Reference image not found: {args.ref}")
    if args.mask and not Path(args.mask).expanduser().is_file():
        raise FileNotFoundError(f"Mask image not found: {args.mask}")

    anchors = {}
    for item in args.anchor:
        if "=" not in item:
            raise ValueError(f"--anchor expects YAW=IMAGE, got {item!r}")
        yk, yp = item.split("=", 1)
        if not Path(yp).expanduser().is_file():
            raise FileNotFoundError(f"Anchor image not found: {yp}")
        anchors[yk] = yp

    import inspect_checks

    res = inspect_checks.inspect_images(
        [str(Path(p).expanduser()) for p in all_images],
        ref=str(Path(args.ref).expanduser()) if args.ref else None,
        brief=str(Path(args.brief).expanduser()) if args.brief else None,
        checks=([*args.checks, "vision"] if vision else args.checks or None),
        **({"vision_mode": vision_mode or "accurate"} if vision else {}),
        crop=args.crop,
        crop_ref=args.crop_ref,
        yaw=args.yaw,
        pose=args.pose,
        mask=str(Path(args.mask).expanduser()) if args.mask else None,
        anchors=anchors or None,
        items=args.items or None,
        prompt=args.prompt,
        ask=args.ask,
        short=args.short,
        device=args.device,
    )
    if args.out:
        out_p = Path(args.out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return res
