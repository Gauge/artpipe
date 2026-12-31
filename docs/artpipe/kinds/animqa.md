---
audience: caller
covers: [tools/artpipe/animqa*.py]
verified: ffb0f4dad
---
# animqa: does this animation play cleanly
Read when: measuring foot slide, pops, timing and loop jumps in an animation.

Run `./art describe animqa` for all options and defaults.

```sh
./art run workflows/artpipe/animqa.json
./art make animqa '{"input":"input/frames","fps":12,"loop":true,"contact_masks":"input/contacts"}'
./art make animqa '{"input":"input/walk.png","directions":4,"columns":8,"padding":2}'
```

## Inputs and limits

Pass `@take/frames`, `@take/frames.json`, `@take/atlas.json`, a naturally sorted directory of equal-size PNGs, or a single untrimmed, unrotated PNG sheet with `columns` (frames per direction). Set `directions` to check equal-length rows independently, and `padding` to exclude gutter pixels. Use transparent, fixed-camera renders (camera motion, foot switches and low texture confuse screen-space estimates). Split clips over 64 megapixels (`8192×8192`) total, counting a minimum 32×32 flow patch per frame. Each direction needs at least 2 frames, and the check for a jump in motion at the loop needs 3.

`loop` inherits playback metadata (default `true`; set `false` for one-shots). Each loop compares its wrap against its interior median (`max_seam_delta` on visible premultiplied RGBA; `max_flow_jump_px` on 90th-percentile DIS optical-flow velocity).

Supply matching planted `contact_masks` (alpha or white on black; empty = airborne) with `check_contacts: true` (required when masks are given). Set `check_contacts: false` for effects without contacts. Without masks, horizontal flow in `ground_band_px` estimates contact slide (`max_slide_px`). Explicit `max_pivot_jitter_px`, `max_slide_px`, `min_iou` or `max_flow_jump_px` turn those checks into hard limits. `durations_ms` declares expected holds (for an atlas) or observed durations (for PNGs), compared within `timing_tolerance_ms` (once per clip or in direction order). Set `max_pop` (`0..1`, default `1` off) to flag spikes in `pop` / `peak_frame`.

## Reading `qa.json` and review sheets

| Codes in `qa.json` | Meaning |
|---|---|
| `silhouette_pop`, `pivot_jitter`, `missing_part`, `stray_speck` | Shape/position jump, hole, or loose speck |
| `light_jump`, `color_jump`, `opacity_jump`, `blurred_frame` | Single-frame paint or blur jump |
| `repeated_frame`, `frames_out_of_order`, `missing_step`, `loop_repeats_frame` | Ordering or count error (drop duplicate end frame on loops) |
| `light_flicker`, `color_flicker`, `figure_hops`, `figure_shakes` | Cycling flicker, hops or shakes across 4+ frames |
| `scale_drift`, `foot_slide` | Size drift or horizontal slip at ground contact |
| `cut_by_edge`, `background_in_hole`, `full_frame_silhouette`, `empty_silhouette` | Edge clip, trapped background, unmasked backdrop, or blank frame |

Zero-based issues in `qa.json` carry a frame and optional box: `severity: "error"` sets `ok: false`; `severity: "note"` flags review items (scale drift, possible limb occlusions, edge touches, subtle colour/repeat notes, inferred contacts and default loop-flow notes). Findings emit warnings without failing the run.

Watch the source clip at playback speed. For small loops (up to 48 px per side), inspect `loop-preview-800.png` at 800%. Check `silhouettes.png` (`alpha_threshold`), `flow.png` (hue = direction, brightness = speed), and `contacts.png` (red = slide, green = contact). `animqa` can miss two dropped frames in smooth motion, small holes, few-pixel shifts in fast motion, and lost feet; loose sparks and dust skip figure checks.
