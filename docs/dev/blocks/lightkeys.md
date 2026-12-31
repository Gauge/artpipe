---
audience: dev
covers: [eval/artpipe/blocks/lightkeys/]
verified: f4ca6e35a
---
# Rendered light and layer answer keys
Read when: building 3D fixtures for the light-split or layering bench.

Select `PY` per the [developer guide](../README.md#environment) and generate CC0 ray-traced cases from the checkout root (use a fresh `--root` per build to preserve earlier sets):

```sh
"$PY" eval/artpipe/blocks/lightkeys/build_cases.py --root output/lightkeys/validation --count 24
"$PY" eval/artpipe/blocks/lightkeys/bench.py layers --data output/lightkeys/validation --out output/lightkeys/layers
"$PY" eval/artpipe/blocks/lightkeys/bench.py lightsplit --data output/lightkeys/validation --out output/lightkeys/lightsplit
```

Variant sets support `--size W H`, `--varied`, `--holdout`, `--seed` and `-j N` (e.g. `--root output/lightkeys/highres --size 1020 816 -j 6`; `--varied --size 512 416 --seed 5800`; `--holdout --size 480 384 --seed 7800`).

Each case writes an `artpipe.flatlit/1` export, lit `layerset.json`, `truth.npz` and `truth.json` (draw order, source rig, shared camera-increasing depth, four full-scene relight references, and per-caster hard Multiply shadow layers). Separate Multiply/Add flat-lit compositing can leave small residuals at fractional-alpha edges.

- `bench.py` runs `layers` or `lightsplit` (`--engine cpu` limits light-split to CPU splits + bevel normals; unfiltered runs include Marigold IID/normals under a priority-1 GPU lease).
- `compare.py --engine cpu|marigold --data LABEL DIR ... --out DIR` scores raw, per-layer scalar, global scalar and global RGB-diagonal albedo ΔE00 (global fits are advisory) while sharing one priority-1 outer lease per model.
- `blocks.py --phase gpu|cpu --data LABEL DIR ... --out DIR` batches SAM 3 discovery, FeynOBG matting, Depth Anything V2 Small, CPU hull fill and shadow checks under one outer lease per model.
- Generator tests: `"$PY" eval/artpipe/blocks/lightkeys/test_lightkeys.py`.
