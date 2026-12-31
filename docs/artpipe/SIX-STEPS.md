---
audience: caller
covers: [tools/artpipe/six_steps.py, tools/artpipe/six_run.py, tools/artpipe/six_rows.py, tools/artpipe/six_page.py, tools/artpipe/six_marks.py, tools/artpipe/six_eye.py, tools/artpipe/six_look.py, workflows/artpipe/six/]
verified: 4f35f1ff
---
# Six steps of a character
Read when: making or checking a character folder

Steps 1–3 make the views, layers and plain base in 2D. Steps 4–6 make the 3D model, rig and objects. Set `three_d=false` to stop after `3-base`.

One folder holds one adult character, from the drawings to the dressed 3D model. Each step reads only
`character.json` and the folder of the step before (steps 5 and 6 may also read `2-layers` and `4-model`),
and writes only its own. Trials go into `_` folders, unchecked.

```
character.json   1-sheet/   2-layers/   3-base/   4-model/   5-rig/   6-objects/
```

Pictures are 832x1216, seen through `1-sheet/camera.json`, named by angle:
`000` front, `090` the figure's left side, `180` back, `270` right side. An object keeps the place it has on
the figure. Models are in metres, +Y up, front +Z, the figure's left +X, soles at 0.

`camera.json` holds `distance_m`, `height_m` and per view (`"0"`, `"90"` …) `focal_pixels`, `axis_column`, `middle_row`, `turn`,
`tilt_down_degrees`. `six_steps.project(camera, angle, points)` is the formula; draw, render and compare only with it.

## One command
```sh
./art character FOLDER --wait 25
```

It checks the folder, starts the first missing step or collects a finished one. `say` tells what is going on or missing. With a `next`, do what `say` asks and run it, else
pass `say` to your user. `later` names what step 6 still lacks. It rebuilds `page.html`.

A failed step runs again with a new seed, three times in all; without a seed it stops at once. A stopped one, or one somebody let pass, restarts only with `--again STEP`. `--again 4-model --keep-body` renews only head and hands.

A step waiting for eyes answers with `look`. View those pictures at full size, then record:

```sh
./art character FOLDER --review 2-layers pass "who looked" "one sentence on what was seen"
```

A small local model may run it, its user looks.

`drawings_disagree` in `step.json` and on the page names contradicting views and sets `needs_review`.

The clothes list describes each item. Doubtful rows come first; fix a wrong word:

```sh
./art character FOLDER --rows
./art character FOLDER --fix feather "over=hat"
```

In step 6 `look_here` lists what the [vision model](../../tools/artpipe/capabilities/dresslook/README.md) doubts, deciding nothing. `six_marks.py FOLDER` adds measured `marks`.

## What starts by itself
| Step | Block | What a person or another agent still does |
| --- | --- | --- |
| `1-sheet` | `refsheet` | Own pictures, a `front.png` or corrected `things.json` go into `_given`. Look at all eight views. |
| `2-layers` | `wardrobe`, `greybody`, `undress` | Look at every layer and [local crossing](LOCAL-DEPTH.md). No vision model: list the [layers](PEEL.md). A given list and `_body` stay. |
| `3-base` | from step 2 | Look at face, hands and body. |
| `4-model` | `basemesh` (~6 min CPU) | Look at head and body beside the drawings. Needs a detectable human face and `trunk` `own`: no animals, masks or `block`. |
| `5-rig` | `charrig` (1–2 min CPU) | Look at the poses. |
| `6-objects`, raw shapes | `6-shapes.json` | Regenerate refused shapes; look at [shapes](SIX-SHAPES.md) and [bands](BANDS.md). |
| `6-objects`, fitting | `dress_stack`, `objectfit` (CPU) | Look at the dressed figure, also posed. |

## character.json
Write these fields once, before step 1: `schema` (`artpipe.character/1`), `id`, `words`, `style`, `age` (18 or
more), `trunk` (`own`, or `block` for short or big-headed figures), `seed`; `height_m` if not 1.75. The check adds `steps`.

## Files of each step

| Step | Required files | Own fields in `step.json` | The check measures |
| --- | --- | --- | --- |
| `1-sheet` | `sheet.png`, `camera.json`, `view_A.png`, `cut_A.png` (the figure alone, transparent) at 000, 090, 180, 270; diagonals 045 to 315 if drawn; `head_A.png` by `crown.py` if anything rises above the head | – | sizes, transparency, camera, crown at one height in all views |
| `2-layers` | per layer `ID/without_A.png` (the figure after taking it off) and `ID/object_A.png` (the object alone and whole, transparent) at 000, 090, 180, 270; more for limb pieces, other files for close ones, see [shapes](SIX-SHAPES.md) | `layers`, outermost first: `id`, `name`, `kind` (`cloth`, `hard`, `hair`; a beard or loose brows are `hair`), `material`, `colour` `#rrggbb`, `under` (ids taken off later, or `base`), `seed`; if needed `form`, `pair`, `views`, `undrawn` (why it has no drawing alone) | every layer complete, order possible, no stage `refused` |
| `3-base` | `camera.json` (unchanged), `base_A.png`, `cut_A.png` at 000, 090, 180, 270 | `trunk` | sizes, same camera, trunk as asked |
| `4-model` | `model.glb`, `render_A.png` (the model alone, transparent) at 000, 090, 180, 270; `camera.json`, one lens for all dressed sides, those of the bare drawings under `base_views` | `layout` (name of the shared mesh layout); `left_out`, views to draw again | skin closed; outline against `3-base/cut_A.png` (`side_A.png`, if there) at least .90 in every view, below .94 named in `model_misses`; `base_views` moved at most 45 pixels and 6 %; crown under the drawn top, sides like the front ± 20 pixels |
| `5-rig` | `rig.glb`, `pose_P_000.png`, `pose_P_090.png` for `rest`, `arms_up`, `squat`, `walk`, `fist`, `mouth_open`, `blink` | – | same mesh as step 4, all bones and face shapes |
| `6-objects` | per layer `ID/object.glb` (in place on the figure, in metres), `dressed.glb`, `turn_A.png` at all eight angles, the same pose pictures as step 5 | `without` `{"ID":"why"}` left out on purpose, `open` for failures | every layer explained, only rig bones |

`model.glb` and `rig.glb` hold one mesh, or `skin` with the separate pieces `eye_l`, `eye_r`, `teeth_up`, `teeth_low`, `tongue`. Bones use the VRM names (`hips`, `leftUpperArm`,
`leftIndexProximal` and so on, with `jaw`, `leftEye`, `rightEye`); face shapes are `blinkLeft`, `blinkRight`,
`browUp`, `browDown`, `aa`, `ih`, `ou`, `ee`, `oh`. Full lists: `BONES` and `SHAPES` in `tools/artpipe/six_steps.py`.

## Recipe of a step
A file named after the step in `workflows/artpipe/six/`, such as `2-layers.json`, lets the command make a step. It is a job with `deliver`, the files for the step's folder.

```json
{"steps": [{"id": "off-{layer}", "kind": "edit", "each": "layers", "input": "{root}/1-sheet/view_000.png",
            "prompt": "The same figure without the {name}.", "seed": "{seed}"}],
 "deliver": [{"from": "@off-{layer}/image.png", "to": "{layer}/without_000.png", "each": "layers"}],
 "own": {"layers": "{layers}"}}
```

`{root}` is a copy of the folder that jobs may read. `{seed}` rises by 1000 with every try. Every field of `character.json` works
the same way. `"each":"layers"` repeats an entry per layer and adds the layer's fields and `{layer}`, its id.
Inside a step `{"each":"layers","value":"@shape-{layer}"}` gives plain references, outermost first. Step 2 takes the
layers from `layers` in `character.json`, later steps from `2-layers/step.json`. `from` may name a folder, or a file of an earlier step such as `{root}/1-sheet/camera.json`, which is handed on unchanged. A delivered `step.json` adds
the step's own fields. An older try moves to `_old-N`.
`"where":{"views":"two"}` keeps an entry only for that value. `{"if_there":PATH}` drops a field or list entry whose file is missing, `"if_made":true` a delivery. `needs` lists files that must lie there first.

Raw shapes start by themselves, not with `--no-shapes`, see [shapes](SIX-SHAPES.md).

## Finish a step by hand
```sh
python tools/artpipe/six_steps.py FOLDER 2-layers --stamp '{"layers":[…]}'
python tools/artpipe/six_steps.py FOLDER 2-layers --review pass "who looked" "one sentence on what was seen"
python tools/artpipe/six_steps.py FOLDER
```

The last line checks.

## Repair a step
Never write into the folder of a finished step. Put the repaired files into `STEP/_new/` and call:

```sh
./art character FOLDER --take 3-base "what was repaired and why"
```

The old version moves to `_old-N`, the repair counts as a fault, and the step waits for eyes again. Later steps
stay valid when no outline moved more than 2 pixels; otherwise the answer names the outdated ones.

`"neckline":"auto"` on a layer with a centred V: the stamp measures its rows and depth from `object_000.png` and `object_090.png`. `openends` with `ends=top` needs them for sealed necks.

## Record what every try cost
```sh
python tools/artpipe/six_steps.py FOLDER 2-layers --run output/artpipe/RUN/manifest.json
python tools/artpipe/six_steps.py FOLDER 4-model --measure 1 -- python my_script.py …
```

`--run` takes a finished Artpipe run. `--measure N` runs a command making N pictures or shapes and records CPU seconds, peak memory and card seconds (excluding queue time).

## Pass, retry or stop
- `pass`: files, measures and the review of exactly these files are all good.
- `retry`: something is missing, wrong or older than the step before. The step may run again with a new seed.
- `stop`: a person must decide. The review said so, the age is missing or under 18, or three tries failed.

The reviewer says `retry` when a drawing shows another person, a layer still sticks
to the figure, the base is not a smooth, plain, bald dummy, or anything comes through in a pose, and `stop` when the
figure looks under age, copies a known character by accident or shows intimate detail; such a picture is thrown away.
