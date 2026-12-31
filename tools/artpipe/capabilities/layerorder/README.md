# layerorder

Order elements front to back from occlusion evidence where they overlap and split the picture into visible layers.

Read when: ordering overlapping elements front to back into visible layers, or reassembling removed front members (such as arms or held items) over a split background set. Follow the [scene guide](../../../../docs/artpipe/LAYERS.md) for full-scene layering.

## Order elements and split visible layers

Pass `input` and `elements` (`elements.json` from [layerfind](../layerfind/README.md) or [layeredge](../layeredge/README.md), or `parts.json` from `segment`).

```sh
./art plan '{"steps":[{"id":"order","kind":"layerorder","input":"input/still.png","elements":"@RUN:edge/elements.json"}]}' --save order-layers
```

Overlapping pairs are ordered from shared-region evidence: default `cue: "both"` uses surface continuity (`edge`) and falls back to nearby colour (`colour`). `depth` (Depth Anything V2 Small on GPU) is `false` by default because region cues are more reliable on overlapping strata. With `strata: true` (default), an element appearing both in front of and behind another splits into `NAME` and `NAME_front` (`NAME_front2` for a second front piece).

Figure parts follow their `rank` field back to front. Unresolved pairs appear in `questions` (up to three; `open_pairs` counts all) in `order.json`; resolve them by setting `rank` in `elements.json`. Duplicate names are numbered (`leg_l`, `leg_l_2`) with a warning. Layers take unclaimed pixels front to back so the composite matches the source exactly without filling hidden pixels; open gaps with [layerwork](../layerwork/README.md) (`do: "gaps"`) before running [layerfill](../layerfill/README.md).

## Reassemble a front group over an accepted removal

For independently moving front parts (such as arms or a hand holding a tool), remove them front to back with `edit` (`operation: "remove"`), lift each with [layeredge](../layeredge/README.md) against the next accepted picture as `plate`, and split the final emptied picture into a layer set. Then run `layerorder` with `input` set to the original picture, `behind` set to the final emptied picture, `layerset` set to the split set from `behind`, and `front_group` listed back to front (omit `elements` and `depth`; leave room in member names for `_forearm` and `_root` suffixes).

Each `front_group` entry needs `name` and full-canvas RGBA `image`, with optional `parent`, `pivot` `[x, y]`, `elbow` `[x, y]` (and `forearm` mask for a curved cut), `bend` (`[[x,y],[x,y]]` or `false`), `round_root` (`true`, `false` or `"whole"`), and `root_under` (the covering layer on the emptied set; omit when `round_root: "whole"`). If an arm sits in front of a held item, list the held item before the arms.

```sh
./art plan '{"steps":[{"id":"fg","kind":"layerorder","input":"input/still.png","behind":"@RUN_REM:rem/pass-01.png","layerset":"@RUN_SET:ord/layerset.json","front_review":true,"front_group":[{"name":"arm_l","image":"@RUN_ARM:edge/cutout.png","parent":"body","pivot":[320,410]}]}]}' --save front-review
```

1. Run with `front_review: true` (and optional `figure` cutout) first. Inspect `front-group.png`, `order.json` and `places/clothes.png`.
2. Rerun without `front_review`, passing `places` with the sheet sign (`{"sheet":"1a2b3c4d","P1":"drop"}`) to assign missing paint (`drop`, `keep`, `draft`, or a member's name) and `goes_too` boxes `[x0,y0,x1,y1]` for shadows cast on clothes. Answers for an older sheet stop. For limbs inside a whole scene, see [people and joints](../../../../docs/artpipe/LAYERS.md#4-people-and-joints).

## Review

Check order.json pairs where things touch: the nearer element must be in front.

Run `./art describe layerorder --full` for fields, defaults, outputs and requirements.
