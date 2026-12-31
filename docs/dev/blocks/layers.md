---
audience: dev
covers: [tools/artpipe/layerset.py, tools/artpipe/psd.py, tools/artpipe/layer_cleanup.py, tools/artpipe/layer_fill.py, eval/artpipe/blocks/layers/, eval/artpipe/blocks/layerfill/]
verified: 4f35f1ff4
---
# Block: layers (layered result, exports, cleanup, CPU fill, answer-key benches)
Read when: changing the layered result model, its exports, layer cleanup or fill, or the layering benches

Plan: [design/LAYERS.md](../design/LAYERS.md).

## Layered result
`layerset.LayerSet(width, height, profile=...)` holds full-canvas straight-alpha RGBA layers. `add` refuses a
duplicate name or a raster that is not `uint8` canvas-sized, and gives `z` one above the top when it is omitted.
`ordered()` sorts by `(z, insertion)`. Per layer: `name`, `group` (folder path, outermost first), `z`,
`completed` (bool mask of synthesised pixels), `blend` (`BLENDS`), `opacity`, `visible`, `role` (`ROLES`),
`side`, `part` (schema id, filled from the name for `character` and `rig` profiles), `source`, `provenance`.

- `composite()` runs `compose.compose_layers`.
- `visible_masks()` is each layer's share of the composite: alpha times opacity times the transmittance of the
  visible Normal layers above; Multiply, Add and Screen layers hide nothing. `test_layerset.py` checks it
  against `compose.re_split`.
- `hidden_masks(threshold=0.5)` is own alpha > 0 where layers above cover at least the threshold.
- `validate()` returns structural problems: names (`NAME_RE`), folder names equal to a layer name, duplicate
  `z`, empty layers, unknown blend or role, and completed pixels outside the alpha or not hidden.
- `lint()` returns export findings: specks under `min_island` pixels, black colour under the transparent
  edge (`bleed_colour` fixes it), and for `rig` blends other than Normal, Multiply and Additive and part names outside the schema.
- `save(dest)` writes `layers/NNN_name.png`, `masks/NNN_name.visible.png`, `masks/NNN_name.completed.png`,
  `composite.png` and `layerset.json` with a SHA-256 per raster; `load` refuses a raster that changed.

- `pivots()` gives each layer a pivot hint: where a rig part meets its `RIG_PARENT` part (shoulder, elbow,
  neck), the bottom centre for figures and elements, else the bbox centre.
- `export_parts(dest, pad=2)` writes trimmed `parts/NNN_name.png` and `parts.json` (`artpipe.layerparts/1`):
  canvas position, size, draw order, group, blend and pivot per part, top-left origin, y down. `pivots`
  (from `supplied_pivots`: `{name: {x, y}}` or a keypoints document's `pivots`) override hints by layer name and
  add `confidence`; without them the file is unchanged. `layerexport` takes them as its optional `pivots` input.

`RIG_PARTS` lists part id, folder path and draw rank, tool neutral. Folder names never equal part names, because
rig tools want every layer name unique. Sets saved with the old `live2d` profile load as `rig`.

## PSD
`psd.write(path, width, height, layers, merged, compression="rle"|"raw", icc=True)` writes PSD version 1, RGB,
8 bits, with an sRGB profile (resource 1039). Each layer is cropped to its alpha bounds and stores channels
R, G, B, then transparency (`-1`), with no layer mask and no clipping. Folders are section dividers (`lsct`).
Names are stored as a Pascal string and as `luni`. Every channel is an even number of bytes, because Pillow's
reader assumes R, G, B, A order and skips a pad byte after an odd offset. `_even_rows` re-encodes the last row
as literals to get there, and raw channels of odd size fall back to PackBits. `psd.read` parses 8-bit RGB
PSDs into full-canvas layers with group paths, plus the merged image.

`test_psd.py` round-trips through `psd.read`, Pillow's PSD plugin and, when `magick` is on PATH,
ImageMagick. ImageMagick folds layer opacity into the alpha it extracts.

## Cleanup
`layer_cleanup.clean(layers, source)` works on a copy and runs `move_specks`, `unmix_edges`, then
`layerset.bleed_colour`.
- `move_specks` gives islands under `min_island` px to the normal layer below that is opaque there, or drops them.
- `unmix_edges` solves each partly transparent pixel's true colour from the source. The layers below are
  composited, and the layers above act as a per-channel affine map (Normal and Multiply). Pixels hidden by half or
  more are left to the fill. Where two partly transparent edges overlap, one equation has several unknowns:
  the upper layers take their nearest unambiguous colour and the lowest takes the remainder. If that cannot
  reproduce the source, the topmost takes the remainder instead.
- `recover_plate_edges` ends `layer_steps.clean`: hard-cut edge pixels over an opaque composite get partial opacity
  (`layer_matte.recover_plate_edge`, shared with `textblock`), on the outer edge only: joined to the outside, no
  pinholes (`PLATE_HOLE`), no new pale pixels. A layer whose pale outline drops by less than `PLATE_MIN_GAIN` keeps
  its edges (`skipped`); most painted layers do.
- `restore_exact(layers, source)` corrects every pixel that misses the source by more than 1 level over black or over white
  (as `rest_error` judges), opacity first, then colour, in the one Normal layer that shows most there. Where no 8-bit colour can, every Normal layer that still shows takes the
  source colour, divided by the Multiply layers above. Hidden pixels keep their fill. `mark_hidden` trims `completed` to
  pixels hidden by half or more.

## CPU fill
`layer_fill.fill_layers(layers, method, extent)` fills hidden pixels and marks them in `completed`.
- Methods, extents, `rim` and `reach`: [layer_fill_check.md](layer_fill_check.md).
- `strip_hidden` makes the visible-only input the fill bench starts from.

## Decomposition
Discovery, edges, order, shadows, model fill, the step capabilities and the import check: [layering.md](layering.md).

## Bench
`build_cases.py` writes `layer_scenes` under the validation root: per style in `layer_scenes.STYLES`, four
scenes (one per background) and two rig-schema characters, all procedural CC0.
`compose_case` builds a case from any layers. The suite (`RULE` exact) scores the answer
key and `layer_cleanup.clean` output (from the answer key, a naive cut whose edge colours come from the picture,
and a speck plant) as clean items. Each `layer_scoring.PLANTS` entry plants one defect, and that entry's target check
must catch it. `layer_scoring.LIMITS` holds the bars. Its docstring explains the measures.

The `layerfill` suite (`RULE` model) strips each case to its visible pixels, fills it, and restores visible
pixels exactly against the composite (as decomposition does against its source). Engines: every CPU method,
and on `layer_real` and `layer_artist` the shared fill of `layer_fill_model` on top of
the CPU `given_auto` fill. `hidden_detail` (Laplacian energy of the fill over the truth) is a fact: ΔE to the
answer key favours smooth guesses. The answer key is the control, and three plants prove the checks fire.

`build_soft.py` writes `layer_soft` (201 cases across 67 elements, 22 of 67 elements / 66 cases held out):
exact straight-alpha foregrounds and three backgrounds per element (plain, busy, close colour) spanning ten
edge types (hair/fur, thin stems/wires, lace/netting, glass/liquid, smoke/glow, motion blur, soft brush,
antialiased vector, pixel art, plain hard) and seven styles; every case verifies `alpha * fg + (1 - alpha) * bg`
with 8 planted defects caught.

`build_subjects.py` writes `layer_subjects` (84 multi-subject scenes at 768x768 and 1024x768 across 45 CC0 and
CC BY 3D models, 15 of 45 subjects / 28 scenes held out by subject): eight composition groups (animals,
vehicles, furniture and small objects, plants, buildings, two or three overlapping clothed adults, same-kind
overlaps, and no main subject; 44 cut-off and 78 held/in-front prop scenes)
stylized per layer across six styles (`toon_3d`, `photoreal`, `flat_vector`, `cel_anime`, `painterly`,
`pixel_art`). Each foreground object is rendered alone in Cycles under shared camera and lights (no
inter-object bounce) alongside an isolated
ray-traced Multiply receiver shadow and part names that fit the subject. Compare the assembled layers with the provided answer key.

Run `"$PY" eval/artpipe/blocks/layers/build_cases.py`, `build_soft.py`, `build_subjects.py`,
`build_real.py --source CANONICAL_VALIDATION_ROOT` and `"$PY" -I .../build_artist.py --keys data/artpipe/answer_keys`,
then `tools/dev/art-dev bench layers` and `bench layerfill`.

`eval/rigtest/render.py EXPORT --output DIR` moves and relights an exported stack or a flat PSD outside Artpipe, to
show gaps, halos and weak fills that a still hides ([README](../../../eval/rigtest/README.md)). It has no pass bar.
