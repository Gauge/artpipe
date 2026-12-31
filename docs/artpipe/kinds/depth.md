---
audience: caller
covers: [tools/artpipe/visual.py, tools/artpipe/depth_map.py]
verified: 7752c897f
---
# depth: how far away each pixel is
Read when: making a depth map from a picture

Fields and defaults: `./art describe depth`. The map stores relative depth with white for near pixels. An outline can look clean while interior relief is wrong, so inspect the shading.

## Choosing an engine

- `da2_small` (default): inverse distance without ComfyUI on a graphics card or processor; requires a mask to clip the sky.
- `engine: da3` (Depth Anything 3 Base): plain distance; inspect heads, thin parts and clear or reflective surfaces.
- `variant: depth-mono` (Depth Anything 3 Mono): estimates its own sky mask; inspect near edges for halos and distant foliage for smearing.

Omitting `engine` switches automatically to `da3` (reported in `picked`) when the step sets any `da3`-only field (`model`, `variant`, `resolution`, `offload`, `weight_dtype`), `"distance":"plain"`, `sky_clip` without a `mask`, or feeds a `diorama` with `mode: relief`.

```json
{"goal":"depth","input":"input/view.png","variant":"depth-mono","sky_clip":true}
```

`sky_clip` pushes detected sky to black (far). Omit it on flat-colour drawings or white paper where Mono finds only patches of sky; supply a mask instead.

## Precision, spacing and horizon

- `"bits":16` writes 65,536 levels instead of 256 to remove banding on smooth surfaces; all Artpipe depth consumers read both.
- `"distance":"inverse"` (`da2_small` supports `inverse` only; `da3` supports both `plain` and `inverse`) gives more precision near the camera; `plain` (`da3` default) spreads levels evenly.

Generated maps record engine, distance and bit depth in the PNG text tag `artpipe_depth`; only 8-bit plain maps from `da3` have no tag. With `da3` and `bits: 16` or `distance: inverse`, the step also keeps `pass-01.exr` (OpenEXR) with raw float distances (larger is farther); `da2_small` writes no OpenEXR file.

- `relight`: omit `depth`; it computes its own `da2_small` map.
- `diorama`: `mode: relief` needs `plain` distance; card mode only needs ordering and generates its own `da3` map if omitted.
- Known horizon: add `"depth":{"sky_clip":true,"mask":"input/sky.png"}` on a `backdrop` brief (or set `sky_clip` and `mask` directly on a `depth` step) using a matching grayscale mask (white sky, black land, grey partial). `da3` Base and `da2_small` require the mask; Mono works with or without one.
