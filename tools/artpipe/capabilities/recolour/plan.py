"""Planning and validation for the CPU recolour building block."""

import recolour

# The value of each shift field that leaves the picture as it is.
STILL = {"hue": 0, "chroma": 0, "chroma_scale": 1, "lightness": 0}
TARGETS = ("color", "palette", "tint", "match_image")


def _moves(step):
    return any(step.get("shift") or ()) or any(step.get(name, still) not in (None, still) for name, still in STILL.items())


def validate(step):
    mode = step.get("mode", "shift")
    space = step.get("space")
    if mode == "shift":
        if space == "srgb":
            raise ValueError("shift mode requires perceptual space 'lab' or 'oklab'")
        if step.get("shift") is not None:
            s = step["shift"]
            if not isinstance(s, list) or len(s) != 3 or not all(type(v) in (int, float) and abs(v) <= 200 for v in s):
                raise ValueError("shift must be a 3-number [dL, da, db] list with values in -200..200")
        if space == "oklab" and any(abs(v) > 1 for v in (*(step.get("shift") or ()), step.get("chroma", 0))):
            raise ValueError("In space oklab shift and chroma count from -1 to 1 (a strong colour has a chroma of about 0.3). "
                             "Name smaller values, or space lab for steps of -200 to 200.")
        if given := [name for name in TARGETS if step.get(name) is not None]:
            raise ValueError(f"mode shift does not read {', '.join(given)}. Use \"mode\":\"map\" to reach a named colour.")
        if not _moves(step):
            raise ValueError("mode shift names no change, so the picture would stay as it is. Name shift, hue, chroma, chroma_scale or "
                             'lightness, or use "mode":"map" with "color":"#RRGGBB" to reach a named colour. '
                             "To change one thing in a picture also name its mask.")
    elif mode == "map":
        sources = sum(
            [
                bool(step.get("color") is not None or step.get("palette") is not None),
                bool(step.get("tint") is not None),
                bool(step.get("match_image") is not None),
            ]
        )
        if sources == 0:
            raise ValueError("map mode requires color, palette, tint or match_image")
        if step.get("color") is not None and step.get("palette") is not None:
            raise ValueError("supply either color or palette, not both")
        if step.get("color") is not None:
            recolour.parse_palette([step["color"]], max_colors=1, label="color")
        if step.get("palette") is not None:
            pal = recolour.parse_palette(step["palette"], max_colors=256, label="palette")
            if step.get("weights_mask") is not None and len(pal) > 3:
                raise ValueError("weights_mask supports 1 to 3 palette colours")
            if step.get("source_palette") is not None:
                src_pal = recolour.parse_palette(step["source_palette"], max_colors=256, label="source_palette")
                if len(src_pal) != len(pal):
                    raise ValueError("source_palette must have the same length as palette")
        if step.get("tint") is not None:
            recolour.parse_palette([step["tint"]], max_colors=1, label="tint")
        if ("match_mask" in step) and ("match_image" not in step):
            raise ValueError("match_mask requires match_image")
    elif mode in ("lock", "quantise"):
        if step.get("color") is not None and step.get("palette") is not None:
            raise ValueError("supply either color or palette, not both")
        if mode == "quantise":
            if step.get("palette") is not None or step.get("color") is not None:
                raise ValueError("quantise mode fits N colours via colors; use lock mode for an explicit palette")
            if step.get("colors") is None:
                raise ValueError("quantise mode requires colors (1..1024)")
        else:
            has_pal = step.get("color") is not None or step.get("palette") is not None
            if not has_pal and step.get("colors") is None:
                raise ValueError("lock mode requires palette, color or colors")
        if step.get("color") is not None:
            recolour.parse_palette([step["color"]], max_colors=1, label="color")
        if step.get("palette") is not None:
            pal = recolour.parse_palette(step["palette"], max_colors=1024, label="palette")
            if step.get("indexed") and len(pal) > 255:
                raise ValueError("indexed PNG lock supports at most 255 opaque palette colours plus 1 transparent slot")
        if step.get("indexed") and (step.get("colors") or 0) > 255:
            raise ValueError("indexed PNG lock supports at most 255 opaque colours")
    elif mode == "key":
        has_single = "key" in step
        has_pair = ("key_ink" in step) or ("key_paint" in step)
        if ("key_ink" in step) != ("key_paint" in step):
            raise ValueError("supply key_ink and key_paint together")
        if not has_single and not has_pair:
            raise ValueError("key mode requires either key or both key_ink and key_paint")
        if has_single and has_pair:
            raise ValueError("use either key or (key_ink, key_paint), not both")
        paper = step.get("paper", [255, 255, 255])
        if not isinstance(paper, list) or len(paper) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in paper):
            raise ValueError("paper expects three RGB byte integers [r, g, b]")
        if step.get("extract") is not None:
            cfg = step["extract"]
            if (
                not isinstance(cfg, dict)
                or set(cfg) - {"ink_min", "paper_tolerance", "gap_px"}
                or any(type(v) is not int for v in cfg.values())
                or not 0 <= cfg.get("paper_tolerance", 0) < cfg.get("ink_min", 0) <= 255
                or not 0 <= cfg.get("gap_px", 0) <= 64
            ):
                raise ValueError("extract needs 0 <= paper_tolerance < ink_min <= 255 and gap_px in 0..64")


def outputs(step):
    extra = {}
    if step.get("indexed"):
        extra["indexed.png"] = {"type": "image", "deliver": True}
    if step.get("mode") == "key":
        extra["ids.png"] = {"type": "image", "deliver": True}
        extra["holes.png"] = {"type": "image", "deliver": True}
        extra["paint.json"] = {"type": "metadata", "deliver": True}
    return extra
