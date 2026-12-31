---
audience: caller
covers: [tools/artpipe/segment.py, tools/artpipe/capabilities/segment/]
verified: 33f852f9c
---
# Plan a named mask
Read when: selecting one part or a group of visible parts in a picture

Supply `input` and a `parts` map. Each key is the name of an output mask. Use `prompt` for a single subject and `phrases` for alternate names of the same subject. Use `things` for distinct subjects that belong in one mask.

Replace the input path with your own picture. This example asks for a ship and the anchor and chain that belong to it. The platform lies in front and must stay out.

```sh
./art plan '{"goal":"segment","input":"input/ship.png","parts":{"subject":{"things":["cargo ship","anchor","anchor chain"],"without":[{"prompt":"wooden platform","in_front":true}]}}}' --save ship-mask
./art doctor --job ship-mask
```

A `things` or `without` entry can be text or an object with its own `box` or `points`. With SAM 3, `within: [x0,y0,x1,y1]` restricts text lookup for one entry or the whole group. Coordinates use source pixels. Give similar objects distinct boxes.

A missing `things` entry stops the step and names the missed item. A missing `without` entry warns. By default an exclusion removes pixels only when it is at most as large as the kept item and overlaps at most half of that item. That avoids erasing the subject when both prompts find the same outline. Set `in_front: true` on an exclusion that should cut through regardless of size or overlap. If it covers the entire result, narrow it or change the selection.

The combined mask in the example is `@id/masks/subject.png`. Read `parts.json` for each member’s finding and mask path. Look at the coloured `preview.png` for the overall result and open the mask at full size for missed thin parts and retained background.

`./art route segment` compares supported prompts, weights and fit. The default `sam3` takes names. Change the words or add a box if it finds a similar object. `engine: sam2` with `sam2_variant: small` takes boxes or points. If you already have a source-sized mask, pass it directly to the next step. For an RGBA cutout of named subjects, use [cutout](cutout.md).

See the [segmentation contract](../../../tools/artpipe/capabilities/segment/README.md) for tracking, layer order, negative points and confidence controls.
