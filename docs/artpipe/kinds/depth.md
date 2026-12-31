---
audience: caller
covers: [tools/artpipe/visual.py, tools/artpipe/depth_map.py]
verified: 4f35f1ff4
---
# depth: how far away each pixel is
Read when: making a depth map from a picture

Fields and defaults: `./art describe depth`.

An outline may look right while the relief inside it is wrong. The map gives relative depth, with white for near pixels. Put a picture at `input/view.png` or use your own path in the project.

## Which model

- The default, `da2_small`, estimates inverse distance without ComfyUI. It can use a GPU or CPU. It needs a mask to clip the sky.
- `engine: da3`, DA3 Base, can use plain distance. Inspect heads, thin parts and clear or reflective surfaces.
- `variant: depth-mono`, DA3 Mono, estimates its own sky mask. Inspect nearby outlines for halos and distant foliage for smearing.

A step without `engine` takes DA3 when it asks for something only DA3 has: `model`, `variant`, `resolution`, `offload`,
`weight_dtype`, `"distance":"plain"`, or `sky_clip` without a mask. So does the map of a `diorama` with `mode` `relief`.
The plan says so under `picked`.

```json
{"goal":"depth","input":"input/view.png","variant":"depth-mono","sky_clip":true}
```

`sky_clip` sends the sky that Mono finds behind everything else. Leave it out for drawings with flat colours or white paper: there it finds only patches of sky. Use a mask for those.

## A finer map

- `"bits":16` writes 65536 levels instead of 256. Smooth surfaces lose their terraces. Every Artpipe step that takes a depth map reads both.
- `"distance":"inverse"` spreads the levels over what is near and flattens what is far. That is what V2 Small makes. `plain`, the DA3 default, spreads them evenly over the whole distance.

The PNG text field `artpipe_depth` of such a map records engine, distance and bits. A map without it holds plain distance in 8 bits.

With DA3 and 16 bits or `inverse`, the step also keeps `pass-01.exr`, the model's own plain distances: there a larger number is farther. V2 Small writes no EXR.

## Which map for which step

- `relight`: leave `depth` out. It makes its own fine map with V2 Small.
- `diorama` with `mode` `relief` turns the map straight into distance: use `plain`.
- `diorama` with cards only needs the order. Without `depth` it makes its own with DA3.

## A known horizon

For a known horizon, add `"depth":{"sky_clip":true,"mask":"input/sky.png"}` to a backdrop brief.
Use a matching grayscale mask with white sky, black land and gray for partial coverage.
White pushes sky to black (far) in the depth map. Check the horizon against the distant terrain.
DA3 Base needs the mask. Mono works with or without one, V2 Small takes only a mask.
Clipping defaults to off. In a standalone `depth` step put these options next to `input`.
