---
audience: caller
covers: [tools/artpipe/six_steps.py, tools/artpipe/six_run.py, tools/artpipe/six_rows.py, tools/artpipe/six_page.py, tools/artpipe/six_marks.py, tools/artpipe/six_eye.py, tools/artpipe/six_look.py, workflows/artpipe/six/]
verified: 849f31f9f
---
# Six steps of a character
Read when: making, running or reviewing a six-step adult character folder (`./art character`).

One folder holds one adult character (`age` 18 or older), from 2D views (steps 1–3) to 3D model, rig and fitted objects (steps 4–6; set `./art config --set three_d=false` to stop after `3-base`). Each step reads `character.json` and the prior step (steps 5–6 also read `2-layers` and `4-model`) and writes only its own folder; unchecked trials go in `_` folders:

```text
character.json   1-sheet/   2-layers/   3-base/   4-model/   5-rig/   6-objects/
```

Views are 832×1216 through `1-sheet/camera.json` (`distance_m`, `height_m`, and per-view `"0"`, `"90"`, ... `focal_pixels`, `axis_column`, `middle_row`, `turn`, `tilt_down_degrees`), named by angle (`000` front, `090` character-left, `180` back, `270` right). Models are in metres (+Y up, +Z front, +X character-left, soles at 0). Project and compare strictly with `six_steps.project(camera, angle, points)`.

## Run, inspect and repair

```sh
./art character FOLDER --wait 25
./art character FOLDER --review 2-layers pass "who looked" "one sentence on what was seen"
./art character FOLDER --rows
./art character FOLDER --fix feather "over=hat"
```

`./art character FOLDER` starts the next missing step or collects a finished one, prints `say`/`next`/`later`, and rebuilds `page.html`. A failed step retries with a new seed up to three times (stops immediately without a seed); restart a stopped or passed step with `--again STEP` (`--again 4-model --keep-body` renews only head and hands). A step waiting for human eyes returns `look`; inspect at full size and record `--review` (a small local model may run the command; its user looks). `drawings_disagree` flags contradicting views (`needs_review`). In step 6, `look_here` lists advisory [vision model](../../tools/artpipe/capabilities/dresslook/README.md) doubts (`six_marks.py FOLDER` adds measured `marks`).

Never edit a finished step folder in place. Put repaired files in `STEP/_new/` and run `./art character FOLDER --take 3-base "what was repaired and why"` (archives the prior version to `_old-N` and requires a new review; later steps stay valid if no outline shifts > 2 px). Manual stamping and cost logging: `python tools/artpipe/six_steps.py FOLDER STEP --stamp JSON | --review ... | --run MANIFEST | --measure N -- CMD`.

## `character.json` and step contracts

Required fields before step 1: `schema` (`artpipe.character/1`), `id`, `words`, `style`, `age` (integer `>= 18`), `trunk` (`own`, or `block` for short/big-headed figures), `seed`, optional `height_m` (default `1.75`). When prompted, save `sheet_sampling` (`steps`, `sampler`, `scheduler` from `liked`) and rerun.

| Step | Auto block & required files | Check & review |
|---|---|---|
| `1-sheet` | `refsheet`: `sheet.png`, `camera.json`, `view_A.png`, `cut_A.png` (000/090/180/270 + diagonals if generated; `head_A.png` if above head); own inputs go in `_given` | Sizes, transparency, camera, shared crown height; inspect all 8 views |
| `2-layers` | `wardrobe`, `greybody`, `undress`: `ID/without_A.png`, `ID/object_A.png`, `step.json` (`layers` outermost first: `id`, `name`, `kind` `cloth`/`hard`/`hair` — beard or loose brows are `hair`, `material`, `colour` `#rrggbb`, `under` IDs taken off later or `base`, `seed`; optional `form`, `pair`, `views`, `undrawn` reason for no isolated picture); see [PEEL.md](PEEL.md), [LOCAL-DEPTH.md](LOCAL-DEPTH.md), [SIX-SHAPES.md](SIX-SHAPES.md) | Complete layers, valid order, no `refused`; inspect layers & crossings |
| `3-base` | From step 2: unchanged `camera.json`, `base_A.png`, `cut_A.png`, `trunk` | Matching camera & trunk; inspect face, hands, body |
| `4-model` | `basemesh` (~6 min processor; requires detectable human face & `trunk: own`, no animals/masks/`block`): `model.glb`, `render_A.png`, `camera.json` (`base_views`), `step.json` (`layout`, `left_out`) | Closed skin; outline IoU ≥ 0.90 (`< 0.94` in `model_misses`); `base_views` drift ≤ 45 px / 6% |
| `5-rig` | `charrig` (1–2 min processor): `rig.glb` (`skin` plus optional `eye_l`, `eye_r`, `teeth_up`, `teeth_low`, `tongue`), `pose_P_000/090.png` (`rest`, `arms_up`, `squat`, `walk`, `fist`, `mouth_open`, `blink`) | Same mesh as step 4, full VRM `BONES` and `SHAPES` (`six_steps.py`) |
| `6-objects` | `6-shapes.json` (skip with `--no-shapes`), `dress_stack`, `objectfit`: `ID/object.glb`, `dressed.glb`, 8 `turn_A.png`, pose renders, `step.json` (`without` `{"ID":"why"}`, `open`); see [SIX-SHAPES.md](SIX-SHAPES.md), [BANDS.md](BANDS.md) | Every layer explained (`without`/`open`), rig bones only; inspect posed figure |

Step recipes live in `workflows/artpipe/six/` (`{root}`, `{seed}` +1000 per try, `"each": "layers"`, `"where"`, `if_there`, `if_made`, `needs`). Setting `"neckline": "auto"` on a centred V layer measures rows/depth for `openends` (`ends=top`).

## Pass, retry or stop

- **`pass`:** files, measurements and visual review of those exact files all pass.
- **`retry`:** missing, wrong or outdated step; reruns with a new seed. Reviewer says `retry` if another person appears, a layer sticks, the base is not a smooth plain bald dummy, or anything pokes through in a pose.
- **`stop`:** a person must decide — review requested stop, `age` is missing or under 18, or three tries failed. Reviewer says `stop` when the figure looks under age, copies a known character by accident or shows intimate detail; discard any such picture immediately.
