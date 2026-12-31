---
audience: caller
covers: [tools/artpipe/shapes.py, tools/artpipe/steer.py, tools/artpipe/capabilities/uikit/]
verified: 4f35f1ff4
---
# icon: one mark at several sizes
Read when: exporting an icon for 16, 24 or 64 pixels

Supply transparent artwork as an `icon` brief, or add the same optical-size options to generated icons, trace or [uikit](../../../tools/artpipe/capabilities/uikit/README.md).
Without a prompt the icon brief uses the CPU uikit layout path. An explicit icon step still requires a prompt.

```json
{"goal":"icon","input":"input/mark.png","optical_inputs":["input/small.png","input/back.png","input/mask.png"],"optical_sizes":[{"size":16,"foreground":1},24,{"size":64,"inset":5,"offset":[0,-1],"background":2,"mask":3}]}
```

Sizes in pixels fit the visible bounding box inside a square. Repeat the same sizes and insets for a family.
Each entry can reference images numbered from 1 in optical_inputs. Backgrounds and masks stretch to the whole square.
Masks use alpha when present and variable, otherwise luminance. Combine foreground over background before applying the mask.
Read `optical/64-icon.png`, the separate layers, and `optical/metrics.json`.
At 50% coverage the report counts holes lost since the selected source and estimates the thinnest stroke from local distance peaks.
Anchor drift is the opacity centroid relative to center in pixels. Clipping reports lost alpha in equivalent opaque pixels.
Inspect contrast, thin ends and internal detail at actual size. The measurements describe the silhouette.

## Generating one

`{"goal":"icon","engine":"klein","steps":12,"sampler":"euler","scheduler":"normal","size":[1024,1024],"seed":17,"prompt":"A barn owl on a fence post, painted icon, centered on a plain light background","cutout":true,"optical_sizes":[64,32]}`
Name a plain background. The cutout can still lose a part of the subject or retain a strip of shadow. Look at the result on both light and dark surfaces.
Dark icons vanish on a dark interface and hairlines turn grey at 32 px. Ask for a light rim or thick strokes, or give the small size its own artwork.
