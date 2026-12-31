---
audience: caller
covers: [tools/artpipe/upscale.py, tools/artpipe/ways.py, tools/artpipe/refine.py]
verified: 4f35f1ff4
---
# upscale: a larger picture
Read when: enlarging a picture, or working on a large one tile by tile

Fields and defaults: `./art describe upscale`.

Without `method`, a picture that gets larger goes through a learned model, which keeps edges crisp. It needs the card and ComfyUI. Naming the `style` matters for `line_art`, which has its own model, and `pixel_art`.

- Pixel art keeps its exact pixels (`nearest`) at a whole scale. It is recognised when pixels are already enlarged to whole blocks, or when `style: pixel_art` is set (up to 256 colours with binary alpha); colour count alone does not trigger `nearest`.
- Transparency is enlarged on its own, so a cut-out keeps a clean edge.
- A picture that gets smaller is resized with Lanczos.
- When the input exceeds 4.5 MP (about 2100 x 2100 pixels for a 4x model, 72 MP native output), `auto` enlarges with Lanczos unless you set `tile_size`, `variant` or `method: esrgan`. That adds no detail, and `warnings` says so. `./art plan` reports `auto`'s choice under `upscale_methods`.
- Without an NVIDIA card, the model or ComfyUI, the step stops before any work and names the other ways. `method: lanczos` runs everywhere and adds no detail.

The model can leave a trace of fine lines in a plain painted area. Look at 200 % and name `method: lanczos` if it shows.

A `method` you name is kept: `lanczos` needs no card, `esrgan` with `variant` picks a learned model. `upscale.json` names the engine that ran and why, except for tiled learned passes.

## Tiles, exact sizes and protected areas

Add `tile_size` (at least 64 pixels) to `upscale` (not CPU methods), `img2img` (the whole picture, as goal `enlarge` does) or `repair` with `mode=inpaint` for a single take. For example, use `{"tile_size":512,"overlap":64,"context":32,"target":[7680,4320],"protect":"input/keep.png"}` with a matching aspect ratio. The exact target stretches the source to fit. Without a target, upscale uses `scale` and repair keeps source size. Targets beyond the native upscaler factor use Lanczos after the model.

Tile size, overlap and extra context use **input pixels for upscale** and **target pixels for repair**. Overlap defaults to zero and can reach half a tile. Context adds model input on each available side, then drops those margins before blending. White on a source-sized protect mask keeps the resized original. Source alpha is resized once. Repair still needs a white edit mask. Small edits are centred in one tile where possible. Large edits can produce competing details across overlaps, especially at high denoise.

`img2img` and `inpaint` sample sources smaller than `work_pixels` (default 1048576, or the model's area) at that area and resize back. Pixels outside the mask stay unedited, though resizing to `target` still applies. Set `work_pixels=0` to sample at source size. For a small edit on a large image, add `tile_size` and `context` so only the mask crop is enlarged.

Use `@id` for the finished image. `tiles.json` records source and target bounds, pass names and seeds. `coverage.png` stores tile counts: zero is allowed outside the mask, while a gap inside it fails the step. `seams.png` shows maximum channel disagreement before blending in overlaps. Inspect joins at 100%. For repair, each expanded tile smaller than `work_pixels` is sampled at that area, so GPU time per tile follows `work_pixels` rather than tile size; set `work_pixels=0` to sample at target pixels. Upscale GPU use follows the expanded tile size, while blend canvases and maps use host RAM proportional to target pixels.
