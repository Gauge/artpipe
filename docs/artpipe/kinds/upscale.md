---
audience: caller
covers: [tools/artpipe/upscale.py, tools/artpipe/ways.py, tools/artpipe/refine.py]
verified: 7752c897f
---
# upscale: a larger picture
Read when: enlarging a picture, or working on a large one tile by tile

Fields and defaults: `./art describe upscale`.

With `method: auto` (default), enlarging uses a learned model via ComfyUI (`style: line_art` selects its own model), shrinking uses Lanczos, and alpha is enlarged separately. Pixel art keeps exact pixels (`nearest`) at integer scales when pixels are already whole blocks or when `style: pixel_art` is set (up to 256 colours with binary alpha; colour count alone does not trigger `nearest`).

When an input exceeds 4.5 megapixels (about 2100 x 2100 pixels for a 4x model, 72 megapixels native output), `auto` falls back to Lanczos (adding no detail, noted in `warnings`) unless `tile_size`, `variant` or `method: esrgan` is set; `./art plan` reports `auto` choices under `upscale_methods`. If a graphics card, weights or ComfyUI are missing, the step stops before work and lists alternatives (`method: lanczos` runs on the processor without adding detail). Inspect plain painted areas at 200% for fine-line traces and switch to `lanczos` if they appear. `upscale.json` records the chosen engine.

## Tiles, exact sizes and protected areas

Add `tile_size` (at least 64 pixels; 4x models only for `upscale`) to `upscale` (learned methods only), `img2img` (as in goal `enlarge`) or `repair` with `mode=inpaint` for one take, for example `{"tile_size":512,"overlap":64,"context":32,"target":[7680,4320],"protect":"input/keep.png"}`. `target` stretches to fit if the aspect ratio differs; without `target`, `upscale` uses `scale` and `repair` keeps source size. Targets above the native model factor resize with Lanczos afterwards.

`tile_size`, `overlap` (0 to half a tile) and `context` (extra input margin dropped before blending) use **input pixels for `upscale`** and **target pixels for `repair`**. A white source-sized `protect` mask preserves resized original pixels; source alpha resizes once. `repair` still requires a white edit mask; large edits can disagree across overlaps at high `denoise`.

`img2img` and `inpaint` sample sources (or expanded repair tiles) smaller than `work_pixels` (default 1,048,576, or model area) at that area and resize back, so repair graphics-card time scales with `work_pixels` rather than tile size; set `work_pixels=0` to sample at source/target pixels. For a small edit on a large image, add `tile_size` and `context` so only the mask crop is enlarged. Pixels outside an edit mask stay unedited aside from `target` resizing.

Reference the result with `@id`. `tiles.json` logs bounds, passes and seeds; `coverage.png` logs tile counts (zero is allowed outside the mask, while a gap inside fails the step); `seams.png` maps pre-blend disagreement—inspect joins at 100%. Upscale graphics-card memory follows the expanded tile size, while blend canvases and maps use host memory proportional to target pixels.
