---
audience: caller
covers: [tools/artpipe/vid2sheet.py]
verified: 7752c897f
---
# vid2sheet: a sprite sheet from a video
Read when: turning a clip or PNG sequence into registered transparent frames

Fields and defaults: `./art describe vid2sheet`.

```sh
./art plan '{"goal":"spritesheet","input":"input/glow.mp4","fps":12,"loop":true}'
./art run workflows/artpipe/vid2sheet.json
```

Inspect extracted frames before running `atlas` and `flipbook`. FFmpeg samples MP4/WebM at `fps` (default 24, optional `start`, exclusive `end`, `max_frames` default 240); a PNG folder or `@id/frames` uses one image per tick.

## Alpha extraction and cleaning

- `alpha: "luma"` (default): discards luma up to `threshold` (0.03), applies `gamma` (1) and unpremultiplies RGB for additive blending.
- `alpha: "max"`: uses brightest channel as coverage (`gamma` does not apply) to preserve saturated additive colours (`./art plan '{"goal":"spritesheet","seed":17,"input":"input/glow.webm","alpha":"max","threshold":0,"fps":24}'`). `threshold: 0` keeps dim glows but can keep dark compression noise; compare on black with source-alpha / destination-one additive blending. Both modes multiply existing PNG alpha by the coverage and write straight red-green-blue-alpha (RGBA).
- `alpha: "key"`: removes border-connected background matching edge shade (optional rough `key` `#rrggbb`, per-channel `tolerance` 0.15; set `key_holes: true` to also clear enclosed matching holes). Clears persistent compression specks (`specks.unsure` in `frames.json` lists frames to inspect). For green garments on green backing, use `matte` instead.
- `alpha: "matte"`: runs ComfyUI BiRefNet per frame and clears faint 1–8/255 haze at a clip-wide level (`haze` in `frames.json`; set `clean_haze: false` for faint smoke or sparks).

## Registration, loops and soft alpha corrections

- `anchor`: `centroid` (default for `luma`/`max`), `fixed` (default for `key`/`matte` on equal-size frames; keeps planted feet stationary using the first visible frame's bottom centre; requires equal-size frames), or `bottom-center` (automatic fallback for variable sizes; recentres moving subjects). Shared crop adds `padding` pixels per side (default 2).
- `loop: true` drops one matching endpoint before alignment (`loop_threshold` default 0.01 premultiplied RGBA difference). Pass `@id/frames.json` (carries count, fps, size, anchor and `anchor_mode`) to `atlas`, then `atlas.json` to `flipbook`.
- **Soft alpha corrections:** pass source-sized grayscale masks (white foreground, black background, grey partial) or RGBA strokes via `corrections` and zero-based `correction_frames` (after selection, before registration/loop drop; single image defaults to frame 0; on `cutout` use `correction`, on `maskparts` add `parts` and `correction_parts`). Optical flow propagates strokes across equal-size frames; add keys on turns or occlusions. Optional `edge_radius` re-estimates edge coverage; `spill: "#00ff00"` subtracts uniform backing from fractional pixels. Inspect `matte-preview/` on black and white and check `matte.json` (fractional pixel counts and mean absolute alpha change over motion-aligned visible union; measure genuine motion separately, as slower edges can lower the value).
