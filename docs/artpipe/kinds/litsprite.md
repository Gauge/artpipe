---
audience: caller
covers: [tools/artpipe/litsprite*.py]
verified: 4f35f1ff4
---
# litsprite: light maps for a sprite
Read when: lighting a flat sprite

On 8 of 12 new sprites its slopes were less than 20 degrees off, not on all. Look at each one before you use it.

For one transparent sprite, plan `{"goal":"litsprite","input":"input/prop.png"}` for the normal and height maps. Set `preview:true` for a lit comparison. The albedo keeps any painted lighting. Without `method` the shape is read by a small depth model (`depth`), which also runs on the processor. For one plain rounded shape, or without any model, use `method:"bevel"`. A `bevel` width without `method` also selects it.

Run `./art run workflows/artpipe/litsprite.json` for a CPU example with matching color and normal maps, plus a normal atlas.
Use one RGBA sprite, a naturally sorted PNG directory such as `@walk/frames`, or a `vid2sheet` frames.json. Keep canvases aligned and at least 3×3.
`./art make litsprite '{"input":"input/item.png","method":"bevel","bevel":6,"strength":5,"quantize":2}'`
`./art make litsprite '{"input":"input/walk","method":"luminance","blur":1,"strength":12,"stability":0.75}'`

- `bevel` rounds the silhouette inward by a pixel width (omitted or `null`: the whole body), ignoring painted outlines. Its `strength` is roundness and does not depend on the sprite's size: 4 is as high as it is wide (a half ball), 1 is faint. The result warns when left and right light would look almost the same. `luminance` treats bright pixels as high. `blur` is Gaussian sigma in pixels and for `luminance` and `depth` `strength` is relief in pixels per unit height. For `depth`, the default `strength` is 0.4 times the frame width. With both settings omitted, `blur` is the width divided by 320 to smooth the grain of the depth model. Setting `strength` alone keeps blur at zero. Set `blur:0` to skip smoothing while keeping automatic strength,. For `luminance` the default strength stays 4.
- `depth` uses Depth Anything V2 Small (`engine:"da2_small"`). `engine:"da3_mono"` needs ComfyUI and a graphics card. `engine:"da3"` is DA3 Base. It is also taken when you set `model`, `resolution` or `multiview`. Use `multiview:true` for 2–24 views of the same subject (32–2048 px per side). More views and higher resolution cost more VRAM.
- For equal-power diffuse renders, set `method:"photometric"` and supply at least three nonzero, independent `lights` vectors, one per PNG, e.g. `[[-1,0,1],[1,0,1],[0,1,1]]` (right, up, toward viewer). Identical alpha and directions spanning three dimensions are required; ill-conditioned sets are rejected. This recovers one albedo and normal set. Shadows and highlights bias the fit. Supply a PNG sequence or an ordered list of image paths as `input`. Inspect `fit.json` and `residual.png` for linear RGB RMS error. `poor.png` marks unlit pixels and errors above `tolerance` (default 0.05). Set `max_poor_fraction` to reject excessive error before preview.
- `stability` in [0,1) blends overlapping heights using backward DIS flow (registered pixels below 32 px). Start at 0.6 and inspect motion trails and loop seams. `quantize` snaps signed normal components before normalization (1–127, 0 off).
- `litsprite.json` lists same-size, straight-alpha PNGs. Reuse `@lit/normal.png` for one image or give `@lit/normal` to `atlas` for a sequence. Load only albedo as sRGB. `opengl` is +Y up and `directx` is +Y down.
- The maps light what faces the viewer: a lamp behind the sprite (negative z) reaches almost nothing. For a light from behind add `rim.png` times the lamp's colour, on the side where the normal turns to the lamp, with `rim_width` 6 to 12 at 1024 px.
- With `method:"bevel"`, a picture without a transparent background is rounded as one rectangle, and the result says so. Cut the subject out first with [cutout](cutout.md).
- AO estimates local valleys. Positive `roughness_luma` smooths bright areas. `emissive_threshold` selects highlights (1 disables). `rim_width` sets the inner edge in pixels. Single-view albedo retains painted light.
- `preview:true` renders the first frame on a Blender quad with left and right lights. Inspect silhouettes, seams and green-channel orientation at target resolution. See `./art describe litsprite` for all settings.
