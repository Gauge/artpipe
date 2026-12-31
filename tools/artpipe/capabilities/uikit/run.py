"""CPU HUD kit exporter: interactive states, nine-slice metadata, atlas and label-box previews."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import atlaspack
import glyphs
from .plan import compute_layout

MIN_LABEL_SIZE = 10
PAGES = 2048, 4096, 8192, atlaspack.MAX_SIDE     # px of the atlas page, the first that holds all states

_SYSTEM_FONTS = (
    "/usr/share/fonts/google-carlito-fonts/Carlito-Regular.ttf",
    "/usr/share/fonts/google-carlito-fonts/Carlito-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
    "/usr/share/fonts/julietaula-montserrat-fonts/Montserrat-Regular.otf",
)


def _hex_rgba(text):
    raw = text.lstrip("#")
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    a = int(raw[6:8], 16) if len(raw) == 8 else 255
    return (r, g, b, a)


def _load_font(size):
    return glyphs.font(max(6, int(round(size))), *_SYSTEM_FONTS)


def _build_state(base, state, margins, focus_color, focus_width):
    arr = np.asarray(base, dtype=np.float32)
    rgb = arr[..., :3]
    alpha = arr[..., 3:4]

    if state == "normal":
        return base.copy()

    if state == "hover":
        lifted = np.clip(rgb * 1.14 + 12.0, 0.0, 255.0)
        out = np.concatenate([lifted, alpha], axis=-1).astype(np.uint8)
        return Image.fromarray(out, mode="RGBA")

    if state == "pressed":
        darkened = np.clip(rgb * 0.84 - 6.0, 0.0, 255.0)
        out = np.concatenate([darkened, alpha], axis=-1).astype(np.uint8)
        img = Image.fromarray(out, mode="RGBA")
        left, top, right, bottom = margins
        w, h = img.size
        cx0, cy0, cx1, cy1 = left, top, w - right, h - bottom
        if cx1 - cx0 >= 2 and cy1 - cy0 >= 3:
            center = img.crop((cx0, cy0, cx1, cy1 - 1))
            img.paste(center, (cx0, cy0 + 1))
        return img

    if state == "disabled":
        luma = 0.2126 * rgb[..., 0:1] + 0.7152 * rgb[..., 1:2] + 0.0722 * rgb[..., 2:3]
        desat = rgb * 0.22 + luma * 0.78
        muted = desat * 0.85 + 24.0
        dim_alpha = np.where(alpha > 0, np.clip(alpha * 0.55, 1.0, 255.0), 0.0)
        out = np.concatenate([np.clip(muted, 0.0, 255.0), dim_alpha], axis=-1).astype(np.uint8)
        return Image.fromarray(out, mode="RGBA")

    if state == "focus":
        img = base.copy()
        w, h = img.size
        rgba = _hex_rgba(focus_color)
        bw = max(1, min(focus_width, min(w, h) // 4 or 1))
        a = arr[..., 3] > 16
        ring = np.zeros((h, w), dtype=bool)
        if np.all(a):
            ring[:bw, :] = True
            ring[-bw:, :] = True
            ring[:, :bw] = True
            ring[:, -bw:] = True
        else:
            # Draw focus ring along the opaque silhouette boundary inside the widget bounds.
            padded = np.pad(a, bw, mode="constant", constant_values=False)
            eroded = np.ones_like(a, dtype=bool)
            for dy in range(-bw, bw + 1):
                for dx in range(-bw, bw + 1):
                    if dx * dx + dy * dy <= bw * bw:
                        eroded &= padded[bw + dy : bw + dy + h, bw + dx : bw + dx + w]
            ring = a & ~eroded
        if not np.any(ring):
            ring[:bw, :] = True
            ring[-bw:, :] = True
            ring[:, :bw] = True
            ring[:, -bw:] = True
        overlay = np.zeros((h, w, 4), dtype=np.uint8)
        overlay[ring] = rgba
        return Image.alpha_composite(img, Image.fromarray(overlay, mode="RGBA"))

    raise ValueError(f"Unsupported state {state}")


def _stretch_ninepatch(img, margins, target_w, target_h, scale, resample_mode):
    left, top, right, bottom = margins
    w, h = img.size
    filt = Image.Resampling.NEAREST if resample_mode == "nearest" else Image.Resampling.LANCZOS

    sl = round(left * scale)
    st = round(top * scale)
    sr = round(right * scale)
    sb = round(bottom * scale)
    scw = target_w - sl - sr
    sch = target_h - st - sb
    if scw <= 0 or sch <= 0:
        raise ValueError(
            f"Target box {target_w}x{target_h} too small for scaled margins {[sl, st, sr, sb]}"
        )

    src_xs = (0, left, w - right, w)
    src_ys = (0, top, h - bottom, h)
    dst_xs = (0, sl, target_w - sr, target_w)
    dst_ys = (0, st, target_h - sb, target_h)

    out = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    for yi in range(3):
        sy0, sy1 = src_ys[yi], src_ys[yi + 1]
        dy0, dy1 = dst_ys[yi], dst_ys[yi + 1]
        if sy1 <= sy0 or dy1 <= dy0:
            continue
        for xi in range(3):
            sx0, sx1 = src_xs[xi], src_xs[xi + 1]
            dx0, dx1 = dst_xs[xi], dst_xs[xi + 1]
            if sx1 <= sx0 or dx1 <= dx0:
                continue
            patch = img.crop((sx0, sy0, sx1, sy1))
            dw, dh = dx1 - dx0, dy1 - dy0
            if patch.size != (dw, dh):
                patch = patch.resize((dw, dh), filt)
            out.paste(patch, (dx0, dy0))
    return out, (sl, st, sr, sb)


def _measure_text(label, font):
    probe = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    draw = ImageDraw.Draw(probe)
    left, top, right, bottom = draw.textbbox((0, 0), label, font=font, align="center")
    return max(0, right - left), max(0, bottom - top), left, top


def _wrap_label(label, font, width):
    lines = []
    for paragraph in label.split("\n"):
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}" if line else word
            if line and _measure_text(candidate, font)[0] > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return "\n".join(lines)


def _fit_label(label, font_size, scale, width, height):
    def layout(size):
        font = _load_font(size)
        bounds = _measure_text(label, font)
        text = label
        if width > 0 and bounds[0] > width:
            text = _wrap_label(label, font, width)
            bounds = _measure_text(text, font)
        return text, font, size, bounds

    def fits(candidate):
        w, h, _, _ = candidate[3]
        return w <= width and h <= height

    largest = max(6, round(font_size * scale))
    smallest = min(largest, max(6, round(MIN_LABEL_SIZE * scale)))
    candidate = layout(largest)
    if fits(candidate) or smallest == largest:
        return candidate

    best = layout(smallest)
    if not fits(best):
        return best
    low, high = smallest + 1, largest - 1
    while low <= high:
        size = (low + high) // 2
        candidate = layout(size)
        if fits(candidate):
            best = candidate
            low = size + 1
        else:
            high = size - 1
    return best


def _readable(image, box):
    """Dark or light lettering, whichever stands out more from the panel below it."""
    under = np.asarray(image.crop((box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"])).convert("RGBa"), float)
    linear = ((under[..., :3].mean((0, 1)) / 255 + 0.055) / 1.055) ** 2.4
    light = float(linear @ [0.2126, 0.7152, 0.0722])
    return (24, 26, 32, 255) if light > 0.18 else (248, 250, 252, 255)


def _render_preview(state_images, stretched_cards):
    pad = 16
    header_h = 22
    label_font = _load_font(12)

    state_w = sum(im.width for _, im in state_images) + pad * (len(state_images) + 1)
    state_h = max(im.height for _, im in state_images) + header_h + pad * 2

    rows = []
    cur_row = []
    cur_w = pad
    max_row_w = max(state_w, 720)
    for card in stretched_cards:
        cw = max(card["image"].width, 140)
        if cur_row and cur_w + cw + pad > max_row_w:
            rows.append(cur_row)
            cur_row = []
            cur_w = pad
        cur_row.append(card)
        cur_w += cw + pad
    if cur_row:
        rows.append(cur_row)

    total_w = max(
        state_w,
        max(
            (sum(max(c["image"].width, 140) for c in r) + pad * (len(r) + 1) for r in rows),
            default=state_w,
        ),
    )
    total_h = state_h + sum(max(c["image"].height for c in r) + header_h + pad for r in rows) + pad

    canvas = Image.new("RGBA", (total_w, total_h), (28, 31, 38, 255))
    draw = ImageDraw.Draw(canvas)

    # Row 1: all interactive states on a subtle dark slate backdrop.
    x = pad
    y = pad
    for name, im in state_images:
        draw.text((x, y), name, fill=(220, 226, 236, 255), font=label_font)
        canvas.alpha_composite(im, (x, y + header_h))
        x += im.width + pad

    # Subsequent rows: stretched nine-slice scale previews with label box guides.
    y = state_h
    for r in rows:
        x = pad
        row_h = max(c["image"].height for c in r)
        for card in r:
            title = f"{card['scale']:g}x {card['size'][0]}x{card['size'][1]}"
            if card["label"] is not None:
                title += " OVERFLOW" if card["overflows"] else " OK"
            title_color = (255, 110, 110, 255) if card["overflows"] else (180, 230, 190, 255)
            draw.text((x, y), title, fill=title_color, font=label_font)
            im_y = y + header_h
            canvas.alpha_composite(card["image"], (x, im_y))
            box = card["label_box"]
            outline = (255, 85, 85, 255) if card["overflows"] else (90, 220, 140, 255)
            if box["w"] > 0 and box["h"] > 0:
                draw.rectangle(
                    [x + box["x"], im_y + box["y"], x + box["x"] + box["w"] - 1, im_y + box["y"] + box["h"] - 1],
                    outline=outline,
                    width=1,
                )
            if card["label"] is not None and not card["overflows"]:
                label, font, _, (tw, th, ox, oy) = card["label"]
                tx = x + box["x"] + (box["w"] - tw) // 2 - ox
                ty = im_y + box["y"] + (box["h"] - th) // 2 - oy
                draw.text((tx, ty), label, fill=_readable(card["image"], box), font=font, align="center")
            x += max(card["image"].width, 140) + pad
        y += row_h + header_h + pad

    return canvas


def run(step, dest, resolve, render):
    del render
    dest = Path(dest)
    src = resolve(step["input"])
    with Image.open(src) as opened:
        orig_mode = opened.mode
        base = ImageOps.exif_transpose(opened).convert("RGBA")

    if "optical_sizes" in step:
        import optical
        optical.export(step, base, dest, resolve)
    w, h = base.size
    margins = list(step["margins"])
    layout = compute_layout(w, h, margins)
    if step.get("layout_only"):
        path = dest / "uikit.json"
        base.save(dest / "panel.png")
        path.write_text(json.dumps(dict(source="panel.png", mode=base.mode, **layout), indent=2) + "\n")
        return path

    states = list(step["states"])
    states_dir = dest / "states"
    states_dir.mkdir(parents=True, exist_ok=True)

    state_images = []
    state_paths = []
    for state in states:
        im = _build_state(base, state, margins, step["focus_color"], step["focus_width"])
        out_path = states_dir / f"{state}.png"
        im.save(out_path)
        state_images.append((state, im))
        state_paths.append(out_path)

    # Reuse the shared Artpipe atlaspack MaxRects packer with edge extrusion and untrimmed nine-slice bounds.
    # All states lie on one page, so a widget is one texture. The page grows to what fits.
    extrude = 1 if step["padding"] > 0 else 0
    for side in (side for side in PAGES if side >= max(w, h) + 2 * (extrude + step["padding"])):
        atlaspack.atlaspack(
            {
                "frames": [str(p) for p in state_paths],
                "trim": False,
                "extrude": extrude,
                "padding": step["padding"],
                "max_size": [side, side],
                "preview": False,
                "fps": 1,
                "loop": False,
            },
            dest,
            lambda p: Path(p),
            None,
        )
        atlas_doc = json.loads((dest / "atlas.json").read_text(encoding="utf-8"))
        if len(atlas_doc["meta"]["pages"]) == 1:
            break
        for page in atlas_doc["meta"]["pages"]:
            (dest / page["image"]).unlink()
    else:
        raise ValueError(f"{len(states)} states of a {w}x{h} panel do not fit one page of {PAGES[-1]} px. Scale the panel down with "
                         "transform or name fewer states.")
    atlas_w = atlas_doc["meta"]["size"]["w"]
    atlas_h = atlas_doc["meta"]["size"]["h"]

    state_records = {}
    for name, frame_row in zip(states, atlas_doc["frames"]):
        f = frame_row["frame"]
        state_records[name] = {
            "file": f"states/{name}.png",
            "size": {"w": w, "h": h},
            "atlas_frame": f,
            "uv": {
                "u0": f["x"] / atlas_w,
                "v0": f["y"] / atlas_h,
                "u1": (f["x"] + f["w"]) / atlas_w,
                "v1": (f["y"] + f["h"]) / atlas_h,
            },
        }

    logical_sizes = step.get("sizes")
    if not logical_sizes:
        logical_sizes = [[w, h], [max(w * 2, w + 64), h]]

    label = step.get("label")
    lp = step["label_padding"]
    font_size = step["font_size"]
    resample = step["resample"]

    scale_entries = []
    stretched_cards = []
    max_overflow_ratio = 0.0
    overflow_count = 0
    notes = [] if label is None else glyphs.warning(_load_font(font_size), [label])
    if max(atlas_w, atlas_h) > PAGES[0]:
        notes.append(f"The atlas is {atlas_w}x{atlas_h} px, larger than {PAGES[0]}: scale the panel down first if your engine takes no such texture.")

    for scale in step["scales"]:
        boxes = []
        for lw, lh in logical_sizes:
            tw = max(1, int(round(lw * scale)))
            th = max(1, int(round(lh * scale)))
            stretched, smargins = _stretch_ninepatch(base, margins, tw, th, scale, resample)
            sl, st, sr, sb = smargins
            pl, pt, pr, pb = (round(v * scale) for v in lp)
            bx = sl + pl
            by = st + pt
            bw = tw - sl - sr - pl - pr
            bh = th - st - sb - pt - pb
            box_dict = {"x": bx, "y": by, "w": bw, "h": bh}

            text_metrics = None
            label_preview = None
            overflows = False
            ratio = 0.0
            if label is not None:
                label_preview = _fit_label(label, font_size, scale, bw, bh)
                wrapped, _, font_px, (text_w, text_h, _, _) = label_preview
                if bw > 0 and bh > 0:
                    ratio_x = text_w / bw
                    ratio_y = text_h / bh
                    ratio = round(max(ratio_x, ratio_y), 4)
                    overflows = text_w > bw or text_h > bh
                else:
                    ratio = 9999.0
                    overflows = True
                if overflows:
                    overflow_count += 1
                    notes.append(f"Label for panel {scale:g}x {tw}x{th} exceeds its inner area at {font_px} px.")
                max_overflow_ratio = max(max_overflow_ratio, ratio)
                text_metrics = {
                    "text": label,
                    "lines": wrapped.split("\n"),
                    "font_px": font_px,
                    "width": text_w,
                    "height": text_h,
                    "overflow_x": text_w > bw,
                    "overflow_y": text_h > bh,
                    "overflows": overflows,
                    "overflow_ratio": ratio,
                }

            boxes.append(
                {
                    "logical_size": [lw, lh],
                    "pixel_size": [tw, th],
                    "scaled_margins": {"left": sl, "top": st, "right": sr, "bottom": sb},
                    "label_box": box_dict,
                    "label_metrics": text_metrics,
                }
            )
            stretched_cards.append(
                {
                    "scale": scale,
                    "size": [tw, th],
                    "image": stretched,
                    "label_box": box_dict,
                    "label": label_preview,
                    "overflows": overflows,
                }
            )
        scale_entries.append({"scale": scale, "boxes": boxes})

    preview = _render_preview(state_images, stretched_cards)
    preview.save(dest / "preview.png")

    payload = {
        "schema": "artpipe.uikit.v1",
        "source": {"file": src.name, "size": {"w": w, "h": h}, "mode": orig_mode},
        "ninepatch": layout,
        "states": state_records,
        "atlas": {
            "image": "atlas.png",
            "meta": "atlas.json",
            "size": {"w": atlas_w, "h": atlas_h},
            "padding": step["padding"],
        },
        "scales": scale_entries,
        "warnings": notes,
        "fonts": [] if label is None else glyphs.used(_load_font(font_size), [label]),
        "summary": {
            "state_count": len(state_records),
            "scale_count": len(scale_entries),
            "box_count": len(stretched_cards),
            "overflow_count": overflow_count,
            "max_overflow_ratio": max_overflow_ratio,
        },
    }
    out_path = dest / "uikit.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out_path


def warnings(step, dest):
    if step.get("layout_only"):
        return []
    return json.loads((dest / "uikit.json").read_text(encoding="utf-8")).get("warnings", [])


def measure(step, path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if step.get("layout_only"):
        valid = doc["center"]["w"] > 0 and doc["center"]["h"] > 0
        return {"states_complete": True, "valid_label_boxes": valid}
    dest = Path(path).parent
    expected_states = step.get("states") or ["normal", "hover", "pressed", "focus", "disabled"]
    src_size = (doc["source"]["size"]["w"], doc["source"]["size"]["h"])

    states_ok = len(doc["states"]) == len(expected_states)
    if states_ok:
        for state in expected_states:
            row = doc["states"].get(state)
            f = dest / "states" / f"{state}.png"
            if not row or not f.is_file():
                states_ok = False
                break
            with Image.open(f) as im:
                if im.size != src_size:
                    states_ok = False
                    break

    boxes_ok = True
    for entry in doc["scales"]:
        for box in entry["boxes"]:
            lb = box["label_box"]
            if lb["w"] <= 0 or lb["h"] <= 0:
                boxes_ok = False
                break

    result = {"states_complete": states_ok, "valid_label_boxes": boxes_ok}
    if "max_overflow_ratio" in step:
        result["overflow_ratio"] = doc["summary"]["max_overflow_ratio"]
    return result
