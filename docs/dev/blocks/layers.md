---
audience: dev
covers: [tools/artpipe/layerset.py, tools/artpipe/psd.py, tools/artpipe/layer_cleanup.py, tools/artpipe/layer_fill.py, eval/artpipe/blocks/layers/, eval/artpipe/blocks/layerfill/]
verified: f4ca6e35a
---
# Block: layers (layered result, exports, cleanup, CPU fill, answer-key benches)
Read when: changing the layered result model, exports, layer cleanup or fill, or the layering benches.

Decomposition order and stages: [layering.md](layering.md).

## Layered result (`layerset.py`)

`LayerSet(width, height, profile=...)` holds full-canvas straight-alpha `uint8` RGBA layers sorted by `(z, insertion)` via `ordered()`. `add` rejects duplicate names or non-canvas rasters and defaults `z` above the top. Per-layer fields: `name`, `group`, `z`, `completed` (synthesised mask), `blend` (`BLENDS`), `opacity`, `visible`, `role` (`ROLES`), `side`, `part` (filled for `character`/`rig`), `source`, `provenance`.

- `composite()` calls `compose.compose_layers`. `visible_masks()` computes visible share (Multiply/Add/Screen hide nothing; verified against `compose.re_split` in `test_layerset.py`). `hidden_masks(threshold=0.5)` returns own alpha covered at least `threshold`.
- `validate()` checks names (`NAME_RE`), folder/layer name collisions, duplicate `z`, empty layers, unknown blend/role, and invalid `completed` pixels. `lint()` flags specks (`min_island`), black transparent edges (`bleed_colour`), and non-`rig` blends/part names (`RIG_PARTS`, where folder names never equal part names because rig tools require unique layer names; legacy `live2d` loads as `rig`).
- `save(dest)` writes `layers/NNN_name.png`, `masks/NNN_name.{visible,completed}.png`, `composite.png` and `layerset.json` with SHA-256 digests (`load` rejects altered rasters).
- `pivots()` computes joint/base/bbox pivot hints; `export_parts(dest, pad=2)` writes trimmed `parts/NNN_name.png` and `parts.json` (`artpipe.layerparts/1`, top-left origin, y down), applying optional `supplied_pivots` (`layerexport` `pivots` input).

## PSD (`psd.py`)

`psd.write(path, width, height, layers, merged, compression="rle"|"raw", icc=True)` writes 8-bit sRGB (resource 1039) PSD v1 with alpha-cropped R/G/B/`-1` channels (no layer mask and no clipping), `lsct` folder dividers, Pascal + `luni` names, and even-byte channels (`_even_rows` / PackBits fallback so Pillow's reader stays aligned). `psd.read` parses 8-bit RGB PSDs into full-canvas layers and merged image. `test_psd.py` round-trips through `psd.read`, Pillow and optional `magick` (which folds opacity into alpha).

## Cleanup and CPU fill

`layer_cleanup.clean(layers, source)` runs on a copy: `move_specks` (reassigns or drops `< min_island` islands), `unmix_edges` (solves fractional-alpha colour from source over composited lower layers and Normal/Multiply upper layers, leaving `>= 0.5` hidden pixels for fill), then `layerset.bleed_colour`. `recover_plate_edges` (end of `layer_steps.clean`) restores outer-edge partial opacity via `layer_matte.recover_plate_edge` when gain meets `PLATE_MIN_GAIN` (`PLATE_HOLE` guards pinholes). `restore_exact(layers, source)` corrects >1-level errors against black/white in the dominant Normal layer while keeping hidden fill; `mark_hidden` trims `completed` to `>= 0.5` hidden pixels.

`layer_fill.fill_layers(layers, method, extent)` fills hidden pixels and marks `completed` ([layer_fill_check.md](layer_fill_check.md)); `strip_hidden` builds visible-only bench inputs.

## Benches

- `layers` (`RULE` exact): `build_cases.py` generates CC0 procedural scenes (`layer_scenes.STYLES`); `layer_scoring.PLANTS` / `LIMITS` test clean keys, naive cuts, specks and planted defects.
- `layerfill` (`RULE` model): strips visible pixels, fills via CPU methods (and `layer_fill_model` over `given_auto` on `layer_real`/`layer_artist`), and restores visible pixels exactly; `hidden_detail` is reported as a fact alongside ΔE.
- `build_soft.py` (`layer_soft`: 201 cases, 67 elements / 22 held out across 10 edge types) and `build_subjects.py` (`layer_subjects`: 84 multi-subject Cycles scenes, 45 models / 15 held out, isolated Multiply shadows).

Build fixtures with `"$PY"` on `eval/artpipe/blocks/layers/build_cases.py`, `build_soft.py`, `build_subjects.py`, `build_real.py --source CANONICAL_VALIDATION_ROOT` and `"$PY" -I .../build_artist.py --keys data/artpipe/answer_keys`, then run `tools/dev/art-dev bench layers` and `tools/dev/art-dev bench layerfill`. For motion/relight inspection outside Artpipe, run `eval/rigtest/render.py EXPORT --output DIR` ([rigtest](../../../eval/rigtest/README.md)).
