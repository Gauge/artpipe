# dresslook

Ask the vision model that is set up where a dressed 3D figure differs from its drawings, and name the piece to look at.

Results vary from one input to the next. Look at each one before you use it.

The last part of step 6 of a [character](../../../../docs/artpipe/SIX-STEPS.md). It shows the model the drawing beside the 3D figure, one region and one angle at a time: head, torso, legs, and the skirt of a long garment, cut out by the joints of the rig. Then every pose picture alone. All answers about one piece become one line with the pictures that show it, under the id of its layer in step 2, worst first. What was seen once comes last and says so. Some things the model often names without a cause, such as an open hand, hidden ears dark gloves or wide, dark trousers: unless a measure bears them out, the line says often a mistake.
It never passes or refuses anything. Without a vision model it says so in look_here under `why`, and the step goes on. It asks as many questions at once as the machine allows (`ARTPIPE_VLM_MAX_SLOTS`); 38 questions take about 10 minutes with six at once. After `minutes`, counted from the first free place of the model, it stops: every region from the front and one side comes first, then the other two sides, the figure at rest, the diagonals and the other poses.
In the recipe of step 6 add this step and deliver its step.json to step.json, so that the page and the command show the list:
`{"id":"eye","kind":"dresslook","character":"{root}/character.json","objects":"@on/objects"}`
For a folder that is finished already: `python tools/artpipe/six_eye.py FOLDER`.

## Example brief

```json
{"goal": "dresslook", "character": "$character", "objects": "$objects"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe dresslook --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `character` | `json` | Required | character.json of a character folder that holds 1-sheet, 2-layers, 4-model and 5-rig. |
| `objects` | `directory` | Required | The finished step 6: turn_A.png at the eight angles and the pose pictures. |
| `poses` | `bool` | `true` | Also look at every pose picture alone for cloth and limbs that go wrong, one question each. |
| `minutes` | `num` · 1 to 120 | `10` | Stop after this long with what is there, counted from the first free place of the model. The record says how many questions were asked. |

## Outputs

Primary file `look.txt` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `look.txt` | `text` | Yes |
| `step.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 700 | 5 | 720 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Look at every place it names, in the pictures themselves. It names some things that are right and may miss some that are wrong.

Use `./art describe dresslook --full` for integrity overrides.
