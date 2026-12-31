---
audience: caller
covers: [tools/artpipe/sprites.py]
verified: ffb0f4dad
---
# animate: cutout parts on keyframes
Read when: moving separate PNG parts by hand-set keyframes.

For bones and shared timelines, use [cutoutrig](../../../tools/artpipe/capabilities/cutoutrig/README.md). Run `./art describe animate` for all fields and defaults.

1. Set canvas `size` `[w, h]`, `count`, `fps`, and `loop`. Keep loop frames `0..count-1` distinct (do not duplicate the start frame at the end).
2. List `parts` back to front (at least one), each with a unique `name` and PNG `input` (children may precede parents). Optional `crop` is `[left, top, right, bottom]` with exclusive right and bottom edges.
3. `pivot` is in source pixels from the cropped top-left (default: center). `at` places that pivot in canvas pixels, or relative to `parent`'s pivot in parent-local coordinates (+Y down).
4. Each keyframe in `keys` sets a unique `frame` in `0..count-1` plus optional `x`, `y` (offsets from `at`), `angle` (clockwise degrees), `sx`, `sy` (scale; negative mirrors), and `opacity` (`0..1`). Channels interpolate independently via part `ease` (`smooth`, `linear`, or `hold`). Because `smooth` stops at every key, give a swing only its two ends.
5. Inspect at target display size for seams, clipping, foot slide, and loop wrap. Use the atlas `pivot` for scene anchoring; part pivots stay internal.
6. Set `pixel_exact: true` for nearest-neighbor resampling without crushing opacity fades or soft shadows; omit (`null`) to auto-enable only when the visible pixels have a small palette and either a clear pixel grid or the size of a small sprite in single pixels; `false` disables auto-selection. Check `atlas.json` and warnings for what ran.
