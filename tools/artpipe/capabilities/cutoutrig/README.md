# cutoutrig

Split registered artwork, bind layers to bones and bake a shared timeline for each facing.

Results vary from one input to the next. Look at each one before you use it.

Use equal-canvas RGBA images from maskparts, a layerset.json (with tree.json) whose layers already have finished joint paint, or a flat image with grayscale masks.
With layerset, cutoutrig reads layers, parents, joints and motions directly from layerset.json and tree.json via layer_motion (including 3D perspective planes, bends via points and hidden back faces), uses the finished joint paint as given and adds none. Parts move that have seconds in their tree motion or stand in play; each makes a whole number of loops in the clip. Optional motion (idle or walk) scales or alternates limb cycles of all parts instead.
For a person from partsplit, supply one source image, part_elements, part_tree and motion (idle or walk). The rig bends whole arms and legs at the detected knees, ankles and elbows, brings the arms down from the pose they were generated in, and fills hidden parts under each joint. Where the body shows on both sides of a part, or a cape hangs behind an arm, the body goes on behind it. A hand or foot that is a part of its own moves with its limb. What a hand holds (held in partsplit) goes with the lower arm, and that arm keeps its generated pose and swings a little; two arms at one thing move with the body. An arm generated with a sharply bent elbow keeps its bend and swings as a whole; the run's warnings name it. From the front or back a walk steps in place, one knee at a time; from the side or three quarters it strides, the far leg behind. The view comes from the joints or from view, and the run's warnings name it. A walk requires both whole leg parts. Best for a walk: a side view in mid-stride with arms and legs apart. The step fails when a joint shows a hole (closed_joints), when a layer paints beyond the figure's own outline (own_outline), when a piece such as a hand comes off what it touched in the picture (whole_figure) or the feet do not leave the ground one after the other (walk_steps); rig.json check has the frames. Manual rigs supply layers, bones, parts and facings instead.
Bones use absolute rest pivots in pixels, optional parent and keys (frame, x, y, clockwise angle). Each part binds a layer to one bone.
Add blend to weight a second bone by projection between the pivots. spacing sets the mesh grid in pixels. rig.json stores vertex weights and topology.
Facings supply back-to-front order and optional part-to-layer swaps. Frames are consecutive clips. layers.ora includes unused variants hidden.
To use the example, bind your registered PNGs as `flat`, `glove`, `body_mask` and `arm_mask` with `--inputs`. Review the animated joints and foot contact at delivery size.
Set pivot in normalized top-left canvas coordinates and either pixels_per_unit or height in metres. Defaults place the pivot at the first visible pose’s bottom centre and make its visible height one metre. Sockets use animmeta coordinates, one sample per output frame in sorted facing order. Keep playback.json with the PNGs when moving frames.

## Example brief

```json
{"goal": "cutoutrig", "images": ["$flat", "$glove"], "masks": ["$body_mask", "$arm_mask"], "layers": {"body": {"image": 0, "mask": 0}, "arm": {"image": 0, "mask": 1}, "glove": {"image": 1}}, "bones": {"root": {"pivot": [100, 150]}, "shoulder": {"parent": "root", "pivot": [147, 110], "keys": [{"frame": 0, "angle": -12}, {"frame": 3, "angle": 18}]}, "elbow": {"parent": "shoulder", "pivot": [161, 145], "keys": [{"frame": 0, "angle": 0}, {"frame": 3, "angle": -38}]}}, "parts": {"torso": {"layer": "body", "bone": "root"}, "sleeve": {"layer": "arm", "bone": "shoulder", "blend": "elbow"}}, "facings": {"front": {"order": ["torso", "sleeve"]}, "rear": {"order": ["sleeve", "torso"], "swaps": {"sleeve": "glove"}}}, "count": 6, "fps": 8, "loop": true}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe cutoutrig --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `images` | list of `image` | Optional |  |
| `layerset` | `layerset` | Optional | A layerset.json (with tree.json) whose layers already carry finished joint paint. Cutoutrig uses that paint as given and adds none. |
| `masks` | list of `image` | Optional |  |
| `part_elements` | `layerelements` | Optional | The elements.json from partsplit for the single source image. |
| `part_tree` | `json` | Optional | The matching tree.json from partsplit with names, joints and parents. |
| `layers` | `object` | `null` |  |
| `bones` | `object` | `null` |  |
| `parts` | `object` | `null` |  |
| `facings` | `object` | `null` |  |
| `motion` | `str` · `"idle"`, `"walk"` | `null` | Basic movement to apply to a person from partsplit. |
| `play` | `object` | `null` | With layerset: part name to seconds a loop, true for a usual pace, false for still. * speaks for all others. |
| `view` | `str` · `"front"`, `"back"`, `"three_quarter"`, `"side"` | `null` | With motion: how the figure is framed. Unset, the joints decide, and the run's warnings and rig.json figure.view say which view was used. It cannot turn a picture: a side walk needs a figure generated from the side. |
| `facing` | `str` · `"left"`, `"right"` | `null` | With motion, in a side or three-quarter view: the way the figure looks in the picture. Unset, the feet and the nose decide. |
| `count` | `int` · at least 1 | Required |  |
| `fps` | `int` · 1 to 1000 | Required |  |
| `loop` | `bool` | `false` |  |
| `pixel_exact` | `bool` | `null` | Use nearest-neighbor resampling so whole source pixels and palette colours stay exact while keeping soft masks and shadow opacity levels. Omit to choose automatically only when a real pixel grid and small palette are measured on visible pixels; false disables auto-selection; true forces nearest resampling. |
| `spacing` | `int` · at least 1 | `16` |  |
| `pivot` | `list` | `null` |  |
| `pixels_per_unit` | `num` · at least 0.001 | `null` |  |
| `height` | `num` · at least 0.001 | `null` |  |
| `sockets` | `object` | `null` |  |

## Outputs

Primary file `rig.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `rig.json` | `json` | Yes |
| `layers` | `directory` | Yes |
| `layers.ora` | `ora` | Yes |
| `composite.png` | `image` | No |
| `layout.json` | `layout` | No |
| `frames` | `directory` | Yes |
| `25d.json` | `asset25d` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `closed_joints` | Structural |
| `own_outline` | Structural |
| `whole_figure` | Structural |
| `walk_steps` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 640 | 4 | 8 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect joint coverage, flipped triangles and occlusion at each facing. Play a walk: one foot at a time leaves the ground, arms swing against the legs.

Use `./art describe cutoutrig --full` for integrity overrides.

## Results

- 4/4 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/cutoutrig/showcase.json`).
