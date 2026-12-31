"""Run the transform op list on one image (and its optional mask)."""
import json

import transform


def run(step, dest, resolve, render):
    image = transform.load(resolve(step["input"]), exif=step.get("exif", "apply"))
    mask = None
    if "mask" in step:
        m = transform.load(resolve(step["mask"]), exif=step.get("exif", "apply"))
        if m.mode != "L" or m.bits != 8:
            import numpy as np
            if m.bits == 16:
                m = transform.Raster(((m.px.astype(np.uint32) + 128) // 257).astype(np.uint8), m.mode)
            im = transform.to_pil(m)
            if m.mode == "P" and m.transparency is not None:
                im = im.convert("RGBA")
            band = im.getchannel("A") if "A" in im.getbands() and im.getextrema()[-1][0] < 255 else im.convert("L")
            m = transform.Raster(np.asarray(band, np.uint8)[..., None].copy(), "L")
        mask = m
    out, mask, record = transform.apply(image, step["ops"], mask=mask, points=step.get("points"),
                                        boxes=step.get("boxes"))
    if soft_pixels(image, step["ops"]):
        record["warnings"] = ["This looks like pixel art, and the soft filter blurs its pixels. "
                              'Add "filter": "nearest" to the scale step to keep them crisp.']
    transform.save(out, dest / "transformed.png")
    if mask is not None:
        transform.save(mask, dest / "mask.png")
    _carry_rims(step, image, out, dest, resolve)
    (dest / "transform.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    return dest / "transformed.png"


def _carry_rims(step, image, out, dest, resolve):
    """A cutout that `despill: "rims"` has finished stays finished in another size or place."""
    from pathlib import Path

    path = Path(resolve(step["input"]))
    if not path.with_name("rims-done.png").is_file() or image.mode != "RGBA" or out.mode != "RGBA" \
            or image.bits != 8 or any(op.get("content") == "mask" for op in step["ops"]):
        return
    import numpy as np
    from cutout_colour import rims_mark, write_rims_mark

    done = rims_mark(path, image.px[..., 3])
    if done is not None:
        mark = transform.Raster(done[..., None].astype(np.uint8) * 255, "L")
        mark = transform.apply(image, step["ops"], mask=mark)[1]
        write_rims_mark(dest, mark.px[..., 0] >= 128, out.px[..., 3])


def soft_pixels(image, ops):
    """A small picture of few colours enlarged with the soft default filter is most likely pixel art."""
    import numpy as np

    height, width = image.px.shape[:2]
    if max(height, width) > 512 or not any(op["op"] == "scale" and "filter" not in op and grows(op, width, height) for op in ops):
        return False
    return len(np.unique(image.px.reshape(height * width, -1), axis=0)) <= 64


def grows(op, width, height):
    factor = op.get("factor", 0)
    size = op.get("size") or (op.get("width", 0), op.get("height", 0))
    return max(factor if isinstance(factor, list) else [factor]) >= 2 or size[0] >= 2 * width or size[1] >= 2 * height


def warnings(step, dest):
    record = json.loads((dest / "transform.json").read_text())
    return [*record.get("warnings", []), *(note for op in record["ops"] if op.get("op") == "grid" for note in op.get("notes", ()))]
