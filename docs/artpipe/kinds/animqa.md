---
audience: caller
covers: [tools/artpipe/animqa*.py]
verified: 4f35f1ff4
---
# animqa: does this animation play cleanly
Read when: measuring foot slide, pops and loop jumps

Run `./art run workflows/artpipe/animqa.json` for a CPU example. Use `./art describe animqa` for all options and thresholds.
`./art make animqa '{"input":"input/frames","fps":12,"loop":true,"contact_masks":"input/contacts"}'` checks naturally ordered, equal-size PNGs.
`./art make animqa '{"input":"input/walk.png","directions":4,"columns":8,"padding":2}'` checks four rows independently, excluding two gutter pixels per side.
Use `@take/frames`, `@take/frames.json` or `@take/atlas.json` in a job. A raw PNG sheet requires `columns` (frames per direction). Supply one sheet of equal-size, unrotated, untrimmed frames or the original sequence before packing. Set `directions` to split consecutive equal-length clips.
The step inherits loop playback (otherwise true). Set `loop:false` for one-shots. Each loop compares the wrap with its own interior median.
`max_seam_delta` limits excess mean premultiplied RGBA change on visible pixels. `max_flow_jump_px` limits excess 90th-percentile DIS velocity change on either side of the wrap.
Supply a matching PNG sheet or directory of planted contact masks (alpha or white on black). Keep continuous contacts in screen order. Empty masks mean airborne. Supplying `contact_masks` requires `check_contacts:true`; for effects without masks, use `check_contacts:false`.
By default, without masks, horizontal flow in the lowest ground band estimates contact, catching body drag, opposite-foot scissor skating, and bidirectional sliding on the spot while letting a steady side-view walk stride pass. `max_slide_px` limits adjacent planted movement in screen pixels.
By default a frame is compared with its neighbours and the clip's own motion. Setting `max_pivot_jitter_px`, `max_slide_px`, `min_iou` or `max_flow_jump_px` makes that number a hard limit. Frame-local findings in `qa.json` include a frame and, when measurable, a place box.

| Codes in `qa.json` | What is wrong |
|---|---|
| `silhouette_pop`, `pivot_jitter`, `missing_part`, `stray_speck` | One frame has another shape or place, a hole, or a loose spot |
| `light_jump`, `color_jump`, `opacity_jump`, `blurred_frame` | One frame is painted differently |
| `repeated_frame`, `frames_out_of_order`, `missing_step`, `loop_repeats_frame` | The order or number of frames is wrong. Drop the last frame of a loop that repeats its first |
| `light_flicker`, `color_flicker`, `figure_hops`, `figure_shakes` | Alternating or cycling flicker, hops or shakes across the clip (4+ frames) |
| `scale_drift`, `foot_slide` | A change in height and area, or horizontal motion at a possible ground contact |
| `cut_by_edge`, `background_in_hole`, `full_frame_silhouette`, `empty_silhouette` | Cut off at any edge (including bottom), backdrop trapped in an enclosed hole, full-frame backdrop left in, or an empty frame |

It often misses two lost frames in a smooth motion, small holes, shifts of a few pixels in fast motion, and lost feet. Loose sparks and dust get no figure checks.

`max_pivot_jitter_px` limits deviations from neighboring midpoints for silhouette centroids and atlas or explicit normalized top-left `pivots`. `min_iou` sets minimum silhouette intersection over union.
With an atlas, `durations_ms` declares expected holds. With PNGs it supplies observed durations. Compare against explicit or inherited `fps`, otherwise median timing, within `timing_tolerance_ms`.
Supply schedules and pivots once per clip or in direction order. With no durations the report marks timing unmeasured.
Read zero-based issues in `qa.json`. `severity: "error"` makes `ok` false. `severity: "note"` asks for review at the stated frame and place. Scale changes, possible limb occlusions, small edge touches, ambiguous white pockets, subtle local colour changes, isolated interior repeats, inferred contact motion and default optical-flow seam findings are notes. Findings generate CLI warnings and leave the run successful. Review the source asset at speed before staging it.
For loops up to 48 px on both sides, a single-leg jump or a missing step can go undetected, so the report asks for review, compares the largest last-to-first change with the usual frame-to-frame change, and names `loop-preview-800.png` for inspection at 800%.
Inspect `silhouettes.png` at 1× using `alpha_threshold`. In `flow.png` hue shows outgoing direction and brightness shows speed. In `contacts.png` red marks sliding, green marks contact.
Use transparent, fixed-camera renders. Camera motion, changing poses, foot switches and low texture can confuse these screen-space estimates.
Split clips above 64 MiPixels (`8192×8192`) in total, counting a minimum 32×32 flow patch per frame. Flow continuity requires at least three frames.

`pop` is the largest change between two frames above the median of its direction, and `peak_frame` the frame it leads to. Set `max_pop` between 0 and 1 to flag a jump; the default of 1 leaves it off.
