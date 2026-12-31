---
audience: caller
covers: [tools/artpipe/segment.py, tools/artpipe/capabilities/segment/]
verified: 7752c897f
---
# Plan a named mask
Read when: selecting one part or a group of visible parts in a picture

Supply `input` and a `parts` map whose keys name the output masks. Use `prompt` for one subject, `phrases` for alternate names of the same subject, and `things` for distinct subjects combined into one mask.

Replace `input/ship.png` with your file. This example selects a ship with its anchor and chain while excluding a platform in front:

```sh
./art plan '{"goal":"segment","input":"input/ship.png","parts":{"subject":{"things":["cargo ship","anchor","anchor chain"],"without":[{"prompt":"wooden platform","in_front":true}]}}}' --save ship-mask
./art doctor --job ship-mask
```

Each `things` or `without` entry is text or an object with `prompt`, `phrases`, `box` or `points` (the last two in source pixels). With `sam3`, `within: [x0, y0, x1, y1]` restricts text lookup for one entry or the whole group. Give similar objects distinct boxes.

A missing `things` entry stops the step and names it; a missing `without` entry warns. By default, an exclusion removes pixels only when it is no larger than the kept item and overlaps at most half of it, preventing self-erasure when both prompts match the same outline. Set `in_front: true` to cut through regardless of size or overlap; narrow or adjust it if nothing remains.

Reference the mask as `@id/masks/subject.png`. Check `parts.json` for per-member findings and paths, `preview.png` for the overview, and each mask at full size for missed thin parts or leftover background.

Run `./art route segment` for engines, weights and fit. Default `sam3` uses words; `engine: sam2` with `sam2_variant: small` uses boxes or points. Pass an existing source-sized mask directly to downstream steps. For RGBA cutouts use [cutout](cutout.md). See the [segmentation contract](../../../tools/artpipe/capabilities/segment/README.md) for tracking, layer order, negative points and thresholds.
