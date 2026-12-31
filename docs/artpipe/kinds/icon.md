---
audience: caller
covers: [tools/artpipe/shapes.py, tools/artpipe/steer.py, tools/artpipe/capabilities/uikit/]
verified: eac92cad8
---
# icon: one mark at several sizes
Read when: exporting an icon for 16, 24 or 64 pixels

Pass transparent artwork to an `icon` brief (without `prompt`, it uses the CPU [uikit](../../../tools/artpipe/capabilities/uikit/README.md) path; an explicit `icon` step still requires `prompt`), or add the same `optical_sizes` options to generated icons or `trace`:

```sh
./art plan '{"goal":"icon","input":"input/mark.png","optical_inputs":["input/small.png","input/back.png","input/mask.png"],"optical_sizes":[{"size":16,"foreground":1},24,{"size":64,"inset":5,"offset":[0,-1],"background":2,"mask":3}]}' --save icon-sizes
```

Each square size fits the visible bounding box (reuse identical sizes and insets across a family). Numbered `optical_inputs` start at `1`; backgrounds and masks stretch to the square (masks read variable alpha if present, else luminance), compositing foreground over background before masking.

Inspect `optical/<size>-icon.png`, individual layers, and `optical/metrics.json` (lost holes at 50% coverage, thinnest stroke estimate, opacity-centroid anchor drift in pixels, and clipped alpha). Inspect contrast and fine strokes at actual size.

## Generating one

```json
{"goal":"icon","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024],"seed":17,"prompt":"A barn owl on a fence post, painted icon, centered on a plain light background","cutout":true,"optical_sizes":[64,32]}
```

Request a plain background and inspect the cutout on light and dark surfaces (cutouts can drop parts or retain shadow strips). Dark icons fade on dark backgrounds and hairlines turn grey at 32 px — ask for thick strokes or a light rim, or supply dedicated small-size art via `optical_inputs`.
