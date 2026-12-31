# cutoutrig

Split registered artwork, bind layers to bones and bake a shared timeline for each facing.

Results vary from one input to the next. Look at each one before you use it.

Read when: binding layered character art to bones and baking animated frames, an OpenRaster stack and `25d.json` metadata. For simpler hand-keyed PNG parts without bones, see [animate](../../../../docs/artpipe/kinds/animate.md).

## Three input modes

Supply `count`, `fps`, optional `loop` (default `false`), and one of three mutually exclusive setups:

- **`layerset`:** pass a finished `layerset.json` (with `tree.json`). Uses finished joint paint as given and adds none. Move parts via tree motion `seconds` or `play` (`{part: seconds | true | false, "*": ...}`), or apply `motion: "idle"` / `"walk"`.
- **`partsplit` figure:** pass one source image in `images`, `part_elements`, `part_tree`, `motion` (`"idle"` or `"walk"`), and `count >= 4`. Optionally set `view` (`front`, `back`, `three_quarter`, `side`) and `facing` (`left` or `right`, for `side` or `three_quarter` only). A walk needs both whole leg parts (side view mid-stride with separated limbs works best); front/back walks step in place, side/three-quarter walks stride.
- **Manual rig:** pass `images` (optional `masks`) plus `layers` (zero-based `image`/`mask` indices), `bones` (absolute `[x, y]` `pivot`, optional `parent`, unique in-range `keys`), `parts` (`layer`, `bone`, optional `blend` second bone with a distinct pivot), and `facings` (back-to-front `order` of every part plus optional `swaps`).

```sh
# From a partsplit figure
./art plan '{"steps":[{"id":"rig","kind":"cutoutrig","images":["input/side.png"],"part_elements":"@RUN:split/elements.json","part_tree":"@RUN:split/tree.json","motion":"walk","count":12,"fps":12,"loop":true}]}' --save walk-rig
# From a finished layerset
./art plan '{"steps":[{"id":"rig","kind":"cutoutrig","layerset":"@RUN:scene/layerset.json","play":{"*":true},"count":24,"fps":12,"loop":true}]}' --save scene-rig
```

## Checks, scale and delivery

- **Structural checks:** fails on open joint holes (`closed_joints`), paint escaping the figure's outline (`own_outline`), detached parts (`whole_figure`), or feet not alternating off the ground (`walk_steps`). Inspect flagged frames in `rig.json`.
- **Options:** set `pixel_exact: true` to preserve pixel-art grids without crushing alpha (`false` disables auto-detection). Set normalized top-left `pivot` and either `pixels_per_unit` or `height` in metres (never both; default bottom-centre, 1 m tall). `sockets` takes one sample per output frame in sorted facing order. Keep `playback.json` beside `frames/` when moving them.

## Review

Inspect joint coverage, flipped triangles and occlusion at each facing. Play a walk: one foot at a time leaves the ground, arms swing against the legs.

Run `./art describe cutoutrig --full` for fields, defaults, outputs and requirements.
