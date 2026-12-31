"""How well the body in a draft without its limbs agrees with the first picture, where the limbs never covered it."""
import json
from pathlib import Path

LIMBS = ("sleeve", "arm", "hand")


def first_picture(path):
    """The picture that a chain of removals began with, when `path` is a draft of one, or None."""
    path, first = Path(path), None
    for _ in range(12):
        file = path.parent.parent / "removal.json"
        if path.parent.name != "candidates" or not file.is_file():
            break
        before = json.loads(file.read_text(encoding="utf-8")).get("picture")
        if not before or not Path(before).is_file():
            break
        path = first = Path(before)
    return first


def widths(first, drafts, dest, *, priority=1):
    """{ID: {"wider_px", "narrower_px"}} for `drafts`, {ID: file}: by how much the body came back wider or narrower beside its limbs than
    `first` shows it. The same measure sets it right in `joint_under.true_behind`. Empty without a figure whose limbs are gone."""
    import numpy as np
    from PIL import Image
    import joint_under
    import layerset
    import segment

    def pixels(path):
        with Image.open(path) as im:
            return np.asarray(im.convert("RGBA"))

    def found(folder, doc, names):
        masks = [pixels(folder / part["mask"])[..., 0] >= 128 for part in doc["parts"] if part["name"] in names and part.get("found") and part.get("mask")]
        return np.logical_or.reduce(masks) if masks else None

    dest, files = Path(dest), {"first": Path(first), **{name: Path(file) for name, file in drafts.items()}}
    batch = [{"image": str(file), "out": str(dest / name), "parts": {"body": {"prompt": "person"}, **({w: {"prompt": w} for w in LIMBS} if name == "first" else {})}}
             for name, file in files.items()]
    docs = dict(zip(files, segment.segment_batch(batch, engine="sam3", clip_foreground="none", overlap="allow", priority=priority)))
    source, limbs = pixels(first), found(dest / "first", docs["first"], LIMBS)
    if limbs is None or found(dest / "first", docs["first"], ("body",)) is None:
        return {}
    out = {}
    for name in drafts:
        draft, body = pixels(files[name]), found(dest / name, docs[name], ("body",))
        if body is None or draft.shape != source.shape or (np.abs(draft.astype(int) - source).max(axis=2) > 24)[limbs].mean() < 0.5:
            continue
        behind = layerset.LayerSet(source.shape[1], source.shape[0])
        behind.add("ground", draft, role="background")
        behind.add("body", np.where(body[..., None], draft, 0).astype(np.uint8))
        report = joint_under.true_behind(source, draft, behind, "body", limbs)[2]
        out[name] = {key: report[key] for key in ("wider_px", "narrower_px")}
    return out
