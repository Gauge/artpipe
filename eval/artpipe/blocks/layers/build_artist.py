"""Build the `layer_artist` answer-key set from artist-made layered rigs (PSDs drawn for 2D rigging).

Unlike `layer_scenes` and `layer_real`, the hidden pixels here were drawn by an artist (the face under the
hair, the neck under the chin, the body under the arms), so they are an independent key for hidden fill and
part completeness.

Conversion, per rig:
1. Read the PSD (`psd.read`) and scale every layer to `HEIGHT` px tall (premultiplied area resampling).
2. Put a flat opaque backdrop under it, so the case looks like an ordinary picture.
3. Bake each Multiply layer into every normal layer below it (colour times the multiply factor). Over is
   linear in premultiplied colour, so the composite is unchanged; self-shading becomes part of the parts.
   Bake each Add (linear dodge) layer into the normal layer just below it, its base (hair lights over their
   lock), clipped at 255; exact where the base is opaque. `mean_abs_vs_psd_merged` records the drift.
4. Merge z-contiguous PSD layers into the coarse parts of the layerise `coarse` profile (`COARSE`).
5. As in `build_real`, drop specks under 16 px (scaling leaves a few) and bleed colour past each edge.

Rigs (local files under data/artpipe/answer_keys/, see NOTICE.md beside each):
- `aka`, `midori`: Aka and Midori by seagetch (Inochi2D example models), CC BY 4.0. PSD "L"/"R" name the viewer's side; the
  layer names here use the figure's side (image right is the figure's left), as `layer_discover` does.

    "$PY" -I eval/artpipe/blocks/layers/build_artist.py --keys DIR [--root DIR]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
from scipy import ndimage

import layer_scenes  # noqa: E402
import layerset  # noqa: E402
import psd  # noqa: E402

SET = "layer_artist"
HEIGHT = 1024
BACKDROP = (232, 228, 220)

# name -> (role, PSD layer names in their PSD order); groups must be z-contiguous in the PSD.
RIGS = {
    "aka": {
        "file": "aka_inochi2d/Aka.psd",
        "style": "cel_anime",
        "licence": "CC BY 4.0 (Aka by seagetch, Inochi2D example models; https://github.com/Inochi2D/example-models)",
        "source": "https://github.com/Inochi2D/example-models/tree/cd95dd00ddff63b1f7d2b84a19914c3c70d05945",
        "coarse": [
            ("tail", ["Fox: Tail"]),
            ("ears", ["Fox: Ear L", "Fox: Ear R"]),
            ("hair_back", ["Back Side Hair L2", "Back Side Hair R2", "Back Side Hair", "Back Side Hair Shadow",
                           "Back Side Hair L1", "Back Side Hair L3", "Back Side Hair R1", "Back Side Hair R3"]),
            ("arm_r", ["Arm L"]),
            ("arm_l", ["Arm R"]),
            ("hand_l", ["Hand R"]),
            ("hand_r", ["Hand L"]),
            ("neck", ["Neck"]),
            ("leg", ["Leg R", "Leg L"]),
            ("body", ["Fox: Body", "Fox: Skirt Frill", "Fox: Skirt", "Fox: Ribbon"]),
            ("face", ["Face", "Side Hair L Shadow", "Side Hair R Shadow", "Front Hair R2 Shadow",
                      "Front Hair L2 Shadow", "Front Hair R1 Shadow", "Front Hair L1 Shadow", "Front Hair C Shadow",
                      "Nose", "Mouth Inner", "Lip", "Eye L Shadow Lower", "Eye L Shadow Upper",
                      "Eye L Eyelid2 Shadow", "Eye L White", "Eye L Eyeball", "Eye L Light", "Eye L Eyelash2",
                      "Eye L Eyelid Side", "Eye L Eyelash1", "Eye L Eyelid", "Eye R Shadow Lower",
                      "Eye R Shadow Upper", "Eye R Eyelid2 shadow", "Eye R White", "Eye R Eyeball", "Eye R Light",
                      "Eye R Eyelash2", "Eye R Eyelid Side", "Eye R Eyelash1", "Eye R Eyelid1"]),
            ("hair", ["Side Hair L", "Side Hair L Light", "Side Hair R", "Side Hair R Light", "Front Hair L2",
                      "Front Hair L2 Light", "Front Hair R2", "Front Hair R2 Light", "Front Hair L1",
                      "Front Hair L1 Light", "Front Hair R1", "Front Hair R1 Ligth", "Front Hair C",
                      "Front Hair C Light"]),
            ("lids", ["Eye L Eyelid2", "Eye R Eyelid2"]),
            ("hair_ornament", ["Leaf"]),
        ],
    },
    "midori": {
        "file": "midori_inochi2d/Midori.psd",
        "style": "cel_anime",
        "licence": "CC BY 4.0 (Midori by seagetch, Inochi2D example models; https://github.com/Inochi2D/example-models)",
        "source": "https://github.com/Inochi2D/example-models/tree/cd95dd00ddff63b1f7d2b84a19914c3c70d05945",
        "coarse": [
            ("tail", ["Tanuki: Tail"]),
            ("ears", ["Tanuki: Ear R", "Tanuki: Ear L"]),
            ("hair_back", ["Back Side Hair L2", "Back Side Hair R2", "Back Side Hair", "Back Side Hair Shadow",
                           "Back Side Hair L1", "Back Side Hair R1"]),
            ("arm_r", ["Arm L"]),
            ("arm_l", ["Arm R"]),
            ("hand_l", ["Hand R"]),
            ("hand_r", ["Hand L"]),
            ("neck", ["Neck"]),
            ("leg", ["Leg R", "Leg L"]),
            ("body", ["Skirt Frill", "Skirt", "Body", "Breast L", "Breast R", "Collar2", "Ribbon", "Collar Ribbon",
                      "Collar", "Heart Robe"]),
            ("face", ["Face", "Side Hair L Shadow", "Side Hair R Shadow", "Front Hair R2 Shadow",
                      "Front Hair L2 Shadow", "Front Hair L1 Shadow", "Front Hair R1 Shadow", "Front Hair C Shadow",
                      "Nose", "Mouth Inner", "Lip", "Eye L Shadow Lower", "Eye L Shadow Upper",
                      "Eye L Eyelid2 Shadow", "Eye L White", "Eye L Eyeball", "Eye L Light", "Eye L Eyeslash2",
                      "Eye L Eyelid Side", "Eye L Eyelash1", "Eye L Eyelid", "Eye L Eyelid2", "Eye R Shadow Lower",
                      "Eye R Shadow Upper", "Eye R Eyelid2 shadow", "Eye R White", "Eye R Eyeball", "Eye R Light",
                      "Eye R Eyelash2", "Eye R Eyelid Side", "Eye R Eyelash1", "Eye R Eyelid", "Eye R Eyelid2"]),
            ("hair", ["Side Hair L", "Side Hair R", "Front Hair L2", "Front Hair R2", "Front Hair L1", "Front Hair R1",
                      "Front Hair C"]),
            ("hair_ornament", ["Leaf"]),
        ],
    },
}


def scale_rgba(rgba, size):
    """Premultiplied area resampling of straight RGBA to (w, h)."""
    f = rgba.astype(np.float32)
    a = f[..., 3:4] / 255.0
    pm = np.concatenate([f[..., :3] * a, f[..., 3:4]], axis=2)
    chans = [np.asarray(Image.fromarray(pm[..., c]).resize(size, Image.Resampling.BOX)) for c in range(4)]
    pm = np.stack(chans, axis=2)
    alpha = np.clip(pm[..., 3:4], 0, 255)
    rgb = np.where(alpha > 1e-3, pm[..., :3] * 255.0 / np.maximum(alpha, 1e-3), 0)
    return np.concatenate([np.clip(np.rint(rgb), 0, 255), np.rint(alpha)], axis=2).astype(np.uint8)


def over(layers):
    """Straight-alpha over-composite of RGBA layers (back to front) onto transparency."""
    acc = np.zeros(layers[0].shape[:2] + (3,))
    a_acc = np.zeros(layers[0].shape[:2] + (1,))
    for rgba in layers:
        a = rgba[..., 3:4] / 255.0
        acc = rgba[..., :3] * a + acc * (1 - a)
        a_acc = a + a_acc * (1 - a)
    rgb = np.where(a_acc > 1e-6, acc / np.maximum(a_acc, 1e-6), 0)
    return np.concatenate([np.clip(np.rint(rgb), 0, 255), np.rint(a_acc * 255)], axis=2).astype(np.uint8)


def tidy(rgba):
    labels, n = ndimage.label(rgba[..., 3] > 0, structure=np.ones((3, 3), bool))
    if n > 1:
        sizes = np.bincount(labels.ravel())
        rgba = rgba.copy()
        rgba[(sizes[labels] < 16) & (labels > 0)] = 0
    return layerset.bleed_colour(rgba, 2)


def convert(rig, psd_path):
    doc = psd.read(psd_path)
    w, h = doc["width"], doc["height"]
    size = (max(1, round(w * HEIGHT / h)), HEIGHT)
    rows = [{"name": "Backdrop", "rgba": np.dstack([np.full(size[::-1] + (3,), BACKDROP, np.uint8),
                                                    np.full(size[::-1], 255, np.uint8)]), "blend": "normal"}]
    for la in doc["layers"]:
        if not la["visible"]:
            continue
        rows.append({"name": la["name"], "rgba": scale_rgba(la["rgba"], size), "blend": la["blend"]})
    # Bake each Multiply layer into every normal layer below it; then drop it.
    baked = []
    for i, r in enumerate(rows):
        if r["blend"] == "normal":
            r["rgba"] = r["rgba"].copy()
            continue
        if r["blend"] == "add":
            base = next(b for b in reversed(rows[:i]) if b["blend"] == "normal")
            a = r["rgba"][..., 3:4] / 255.0
            base["rgba"][..., :3] = np.clip(np.rint(base["rgba"][..., :3] + a * r["rgba"][..., :3]), 0, 255).astype(np.uint8)
            baked.append(r["name"])
            continue
        if r["blend"] != "multiply":
            raise ValueError(f"{r['name']}: blend {r['blend']} is not handled")
        a = r["rgba"][..., 3:4] / 255.0
        k = 1 - a + a * r["rgba"][..., :3] / 255.0
        for below in rows[:i]:
            if below["blend"] == "normal":
                below["rgba"][..., :3] = np.clip(np.rint(below["rgba"][..., :3] * k), 0, 255).astype(np.uint8)
        baked.append(r["name"])
    normal = [r for r in rows if r["blend"] == "normal"]
    index = {r["name"]: n for n, r in enumerate(normal)}
    layers = [{"name": "background", "rgba": normal[0]["rgba"], "role": "background"}]
    used = {"Backdrop"}
    last = 0
    for name, members in rig["coarse"]:
        pos = [index[m] for m in members]
        if pos != list(range(pos[0], pos[0] + len(pos))) or pos[0] != last + 1:
            raise ValueError(f"{name}: members are not z-contiguous after the previous group")
        last = pos[-1]
        used.update(members)
        side = name[-1] if name[-2:] in ("_l", "_r") else None
        layers.append({"name": name, "rgba": tidy(over([normal[p]["rgba"] for p in pos])), "role": "part",
                       "group": ("figure",), "side": side})
    missing = [r["name"] for r in normal if r["name"] not in used]
    if missing:
        raise ValueError(f"PSD layers not in any group: {missing}")
    merged = scale_rgba(doc["merged"][..., :4] if doc["merged"].shape[2] >= 4 else
                        np.dstack([doc["merged"], np.full((h, w), 255, np.uint8)]), size)
    return layers, size, {"baked_multiply": baked, "psd_layers": len(doc["layers"])}, merged


def build(root: Path, keys: Path) -> Path:
    set_dir = root / SET
    if (set_dir / "cases").exists():
        shutil.rmtree(set_dir / "cases")
    set_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rid, rig in RIGS.items():
        path = keys / rig["file"]
        if not path.is_file():
            continue
        layers, size, facts, merged = convert(rig, path)
        case = layer_scenes.compose_case(layers, size, case_id=f"{rid}_coarse", subject="character",
                                         style=rig["style"], background="flat", edge="artist", seed=0,
                                         profile="coarse", vars={"rig": rid})
        man = layer_scenes.write_case(case, set_dir)
        a = merged[..., 3:4] / 255.0
        flat = merged[..., :3] * a + np.array(BACKDROP) * (1 - a)
        drift = float(np.abs(case.source[..., :3].astype(float) - flat).mean())
        man.update({"style": rig["style"], "tags": ["artist_rig", "hidden_drawn"],
                    "source": {"kind": "artist_psd", "url": rig["source"], "file": rig["file"],
                               "builder": "eval/artpipe/blocks/layers/build_artist.py", **facts,
                               "mean_abs_vs_psd_merged": round(drift, 3)},
                    "licence": rig["licence"]})
        rows.append(man)
    doc = {"schema": "artpipe.block_cases/1", "set": SET, "blocks": ["layers", "layerfill", "layerise", "layerfind", "layeredge", "layershadow", "layerorder"],
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "builder": "eval/artpipe/blocks/layers/build_artist.py", "cases": rows}
    path = set_dir / "manifest.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    import harness

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, help="validation root to write to (default: the harness's)")
    ap.add_argument("--keys", type=Path, required=True, help="folder holding the downloaded rigs (answer_keys/)")
    args = ap.parse_args(argv)
    root = args.root or harness.validation_root()
    path = build(root, args.keys)
    print(json.dumps({"ok": True, "manifest": str(path), "cases": len(json.loads(path.read_text())["cases"])}))


if __name__ == "__main__":
    main()
