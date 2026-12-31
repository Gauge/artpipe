---
audience: caller
covers: [tools/artpipe/diorama*.py, tools/artpipe/spatial.py, tools/artpipe/depth_map.py]
verified: 9c95d04e5
---
# diorama: give a backdrop depth
Read when: turning one painting or photo into cards, a relief or projection planes

Results vary from one input to the next. Look at each one before you use it.

Choose `mode: "layers"` for separate cards, `"relief"` for a textured surface, or `"projection"` for measured camera-space planes. Keep the source. See `./art describe diorama --full` for fields.

```sh
./art plan '{"goal":"diorama","input":"input/view.png","depth":"input/z.png","mode":"layers","count":3,"fill":"cpu","preview":false}' --save backdrop
./art doctor --job backdrop
```

Provide a matching depth image with white near, or omit `depth` for model-based depth. `invert` reverses the supplied depth. Depth bands keep parts together where their outlines are captured. Choose ascending `cuts` to set the boundaries yourself. For an opaque source, supply full-canvas foreground `masks` back to front instead of depth. A mask with any transparency is read by its alpha, an opaque one by its brightness. The masked route uses processor fill and skips depth estimation.

Inspect the first and last preview views for thin parts or smeared reveals. `fill: "inpaint"` uses ComfyUI and is available for depth layers. The stronger the fill, the more it can invent. `scene.json` records `fill`, and with `masks` also `coverage`. Work on a copy and compare against the source.

For relief, `split` cuts sharp depth jumps and a rear projection covers gaps. Use `solid: true` before preparing the relief as a closed mesh. For projection, supply `proxies` in camera space, +Y up and looking down −Z. Ground planes use `y`, walls use `x`, card rectangles start at top left.

Use the original vertical field of view in `fov` when known. `scene.glb` and its layer images share source framing. Enable `preview` for a Blender reference view and lateral dolly. See [parallax](parallax.md) to reuse the cards in a moving view.
