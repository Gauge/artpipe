---
audience: caller
covers: [tools/artpipe/vid2sheet.py]
verified: 4f35f1ff4
---
# vid2sheet: a sprite sheet from a video
Read when: turning a clip or PNG sequence into registered transparent frames

Fields and defaults: `./art describe vid2sheet`.

- Plan the frames with `./art plan '{"goal":"spritesheet","input":"input/glow.mp4","fps":12,"loop":true}'`. Look at them, then run `atlas` and `flipbook`.
- FFmpeg samples MP4 or WebM at `fps` (default 24). Set `start` and exclusive `end` in seconds and `max_frames` (default 240). A PNG directory or `@id/frames` in a step uses one image per tick at that rate.
- For effects on black, `"alpha":"luma"` (default) discards luma up to `threshold` (0.03), raises the rest to `gamma` (1) and unpremultiplies RGB for additive blending.
- For solid backgrounds use `"alpha":"key","key":"#00ff00","tolerance":0.15` (maximum per-channel difference on a 0–1 scale). The true shade is read from the edge of each frame: leave `key` out for any plain backing, or name it roughly. By default only key-coloured regions connected to the border are removed; enclosed matching regions and interior clothing stay. Set `"key_holes":true` to also remove enclosed inner holes matching the key colour (default `false`). `"alpha":"matte"` runs the ComfyUI BiRefNet cutout once per frame.
- For green clothes on green ground, use `"alpha":"matte"`; keying can confuse olive, forest, sage or lime garments with the green backing, especially at the frame edge.

- `"alpha":"matte"` clears loose haze with an opacity of 1 to 8 of 255, at one height measured over the whole clip, so edges do not flicker. `haze` in `frames.json` counts the pixels per frame and the result says the sum. `"clean_haze":false` keeps it for smoke, glow or sparks that are meant to be faint. The other alpha modes are not cleaned.
- `"alpha":"key"` clears small faint specks that video compression leaves where the figure was one frame earlier, if they stay unchanged for two or more frames in a faded shade of the figure. Moving, solid or differently coloured small things stay. `specks` in `frames.json` gives the pixels cleared per frame and the `unsure` frames, where a speck was kept because it may be real. The warning in that file names the PNGs to inspect.
- Use `anchor` of `centroid` (alpha-weighted), `bottom-center`, or `fixed`. When omitted, luma and max keep `centroid`; key and matte use `fixed` when all extracted frames have the same width and height, and automatically fall back to `bottom-center` for variable-size frames. An explicit `fixed` anchor still requires equal-size frames. `fixed` keeps planted feet stationary for walking on the spot or stationary-camera clips, while `bottom-center` re-centres a subject moving across the frame. Fixed uses the first visible frame’s bottom center in source coordinates across equal-size frames, so a waving arm cannot move the feet. Explicit `bottom-center` and `centroid` registration remain available. The shared crop adds `padding` pixels per side (default 2).
- `"loop":true` drops one matching endpoint before alignment. `loop_threshold` (default 0.01) limits mean absolute premultiplied RGBA difference over visible pixels on a 0–1 scale.
- The step writes `frames/` and `frames.json` with count, fps, size, pixel anchor and `anchor_mode`; the step result also names `anchor_mode`. Pass `@id/frames.json` to `atlas` to inherit timing, pivot, loop and blend, then its `atlas.json` to `flipbook`.

## Additive clips on black

Run `./art run workflows/artpipe/vid2sheet.json` for a self-contained PNG example.
To sample a clip, use `./art plan '{"goal":"spritesheet","seed":17,"input":"input/glow.webm","alpha":"max","threshold":0,"fps":24}'`.
The max mode uses the brightest channel as coverage, preserving saturated colors when blended.
The default threshold drops pixels whose brightest channel is at most 0.03 on a 0–1 scale.
A threshold of zero keeps faint glows and can also retain nearly black noise.
Use zero for clean, dim sources. On compressed clips, compare the black level with the faintest intended glow.
Gamma applies only to luma.
Both modes keep independent PNG transparency and write straight RGBA.
For additive rendering, use source alpha and destination one as the blend factors.
Compare the sheet on black with the decoded clip before lighting the sprite in a scene.

## Soft alpha corrections

Use a source-sized grayscale image to replace alpha or RGBA strokes to correct part of it.
White means foreground, black background and gray fractional opacity. Stroke alpha controls the amount of correction.
On `cutout` pass `"correction":"input/edges.png"`. On `vid2sheet` and `maskparts` use
`"corrections":["input/a.png","input/b.png"],"correction_frames":[0,4]`.
Indices start at zero after frame selection, before registration or dropping a loop duplicate. A single image defaults to frame zero.
For `maskparts`, also supply its required `parts` object. For multiple parts, define those names there and supply one `correction_parts` name per correction, e.g. `"correction_parts":["left","right"]`.
Optical flow carries strokes in both directions on equal-sized frames. Adjacent keys blend by time. Add keys where a subject turns or passes behind another.
Optional `edge_radius` estimates coverage from local colors within a pixel radius before strokes. Zero keeps the original estimate.
Use `"spill":"#00ff00"` to subtract a known uniform backing from fractional pixels. Inspect `matte-preview/` on black and white.
`matte.json` gives fractional pixel counts and mean absolute alpha change before and after correction over the motion-aligned visible union (0–1).
Measure genuine motion separately. Slower edges can also lower that value.
