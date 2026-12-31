---
audience: caller
covers: [tools/artpipe/sprites.py]
verified: 4f35f1ff4
---
# animate: cutout parts on keyframes
Read when: moving separate PNG parts by hand-set keys

For bones and shared timelines use [cutoutrig](../../../tools/artpipe/capabilities/cutoutrig/README.md). Fields and defaults: `./art describe animate`.

1. Set canvas `size` `[w, h]`, `count`, `fps`, and `loop`. Keep frames `0..count-1` distinct on loops (no duplicate end frame).
2. List `parts` back to front, with at least one entry, each with a unique `name` and PNG `input` (children may precede parents). Optional `crop` is `[left, top, right, bottom]` with exclusive right/bottom edges.
3. `pivot` is in source pixels from the cropped top-left (default: center). `at` places that pivot in canvas pixels, or relative to `parent`'s pivot in parent-local coordinates (+Y down).
4. Each keyframe in `keys` takes `frame` plus optional `x`, `y` (pixel offsets from `at`), `angle` (clockwise degrees), `sx`, `sy` (scale; negative mirrors), and `opacity` (`0..1`). Keyframe `frame` values must be unique and in `0..count-1`. Channels interpolate independently using part `ease` (`smooth`, `linear`, or `hold`). `smooth` comes to rest at every key: give a swing only its two ends, not the middle.
5. Inspect at target screen size for seams, clipping, foot slide, and loop wrap. Use the atlas `pivot` for in-game anchoring; part pivots stay internal.
6. Set `pixel_exact: true` to force nearest-neighbor resampling so whole source pixels stay exact without crushing opacity fades or soft shadows. Omit it (or use `null`) to choose it automatically only when a real pixel grid and small palette are measured on visible pixels; `false` disables automatic selection. `atlas.json` metadata and step warnings report what was chosen and why.
