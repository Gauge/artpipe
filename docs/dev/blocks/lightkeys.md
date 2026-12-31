---
audience: dev
covers: [eval/artpipe/blocks/lightkeys/]
verified: 4f35f1ff4
---
# Rendered light and layer answer keys

Read when: building 3D fixtures for the light-split or layering bench.

Choose `PY` as in the [developer guide](../README.md#environment), then generate the `rendered` case set from the project root.

```sh
"$PY" eval/artpipe/blocks/lightkeys/build_cases.py --root output/lightkeys/validation --count 24
"$PY" eval/artpipe/blocks/lightkeys/bench.py layers --data output/lightkeys/validation --out output/lightkeys/layers
"$PY" eval/artpipe/blocks/lightkeys/bench.py lightsplit --data output/lightkeys/validation --out output/lightkeys/lightsplit
```

The CPU renderer intersects orthographic rays with original CC0 3D solids. The default set crosses
three non-human subjects, two shading styles and four light rigs. Every scene has a background,
two props and a costumed subject. Pass `--seed` to change the deterministic layout offsets. Pass a
fresh root for each build to preserve earlier case sets. No external assets are required.

```sh
"$PY" eval/artpipe/blocks/lightkeys/build_cases.py --root output/lightkeys/highres --size 1020 816 -j 6
"$PY" eval/artpipe/blocks/lightkeys/build_cases.py --root output/lightkeys/varied --varied --size 512 416 --seed 5800 -j 6
"$PY" eval/artpipe/blocks/lightkeys/build_cases.py --root output/lightkeys/holdout --holdout --size 480 384 --seed 7800 -j 6
```

The high-resolution set keeps the original framing, seeds, materials and lights. The varied set
crosses four looks with six layouts, including two isolated glossy objects, two clothed adult
figures, an interior with an emissive lamp and a desert landscape. The cel variants have black or
coloured outlines. Twelve cases resolve four subpixel samples per element and cast shadow.
The holdout draws new source rigs for each case and varies the placement, scale and palette of
the varied layouts.
At soft edges the reference first resolves each isolated element's pigment, diffuse product and
additive highlight, then alpha-composites the resulting lit layers. The flat-lit stack's separate
Multiply and Add operations can leave a small edge residual where alpha is fractional.

Each case has an `artpipe.flatlit/1` export, a lit `layerset.json` and `truth.npz` for the
light-split loader. An element's full layer comes from a separate visibility query against its own
geometry, including the pixels another element covers. `truth.json` records draw order, the exact source
rig and the four full-scene relight references. Depth is shared across layers and increases toward
the camera. The reference PNGs retain the pixel-centre geometry and pigment under the new lights,
with recomputed diffuse shading, point fill, rim, specular and cast shadows. Cast shadows are separate
hard Multiply layers on the ground, one per caster. Overlapping masks compound their tint.

The wrapper runs the rendered cases through both existing suites' variants and scorers. `--engine cpu` limits
light-split to the anchored and Retinex splits with bevel normals. The unfiltered run also uses
Marigold IID and normals under the standard GPU lease when the local weights are installed. The
light-split scorer measures its own directional diffuse relighting against the truth normals and
albedo. The exported full-scene PNGs support additional comparisons against point fill, highlights
and shadows. The layers suite tests hidden colour, occlusion order and cleanup with supplied layers.

```sh
"$PY" eval/artpipe/blocks/lightkeys/compare.py --engine cpu \
  --data baseline output/lightkeys/validation --data highres output/lightkeys/highres --out output/lightkeys/compare-cpu
"$PY" eval/artpipe/blocks/lightkeys/compare.py --engine marigold \
  --data baseline output/lightkeys/validation --data highres output/lightkeys/highres --out output/lightkeys/compare-marigold
"$PY" eval/artpipe/blocks/lightkeys/blocks.py --phase gpu \
  --data highres output/lightkeys/highres --data varied output/lightkeys/varied --out output/lightkeys/blocks-gpu
"$PY" eval/artpipe/blocks/lightkeys/blocks.py --phase cpu \
  --data highres output/lightkeys/highres --data varied output/lightkeys/varied --out output/lightkeys/blocks-cpu
```

The paired comparison scores the existing light-split engines and reports raw, per-layer scalar,
global scalar and global RGB-diagonal albedo ΔE00. It fits gains in linear RGB over visible pixels
across the entire image, including the backdrop. The two global fits are advisory. A single RGB
diagonal corrects global colour balance without letting individual materials fit independently.
Both resolutions share one priority-1 outer lease per model in the Marigold run. The worker
inherits that lease. Completed model predictions are saved in the comparison's inference folder.

The block runner batches SAM 3 discovery, FeynOBG matting and Depth Anything V2 Small under one
priority-1 outer lease each. Discovery receives flattened pictures. Edge receives deterministic rough
visible masks. Order receives exact silhouettes without draw order and scores overlapping foreground
pairs. CPU hull fill receives exact visible layers. CPU shadow detection receives exact visible
caster masks. The conditional shadow item supplies per-caster support to measure transmission
estimation. Results include
per-case checks, predictions and pass counts by corpus and style.

Run the generator tests with `"$PY" eval/artpipe/blocks/lightkeys/test_lightkeys.py`.
