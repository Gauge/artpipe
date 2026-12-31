# undress

Take the clothes and objects off a drawn figure in four views, layer by layer, down to a plain grey dummy.

Results vary from one input to the next. Look at each one before you use it.

It runs `tools/artpipe/peel.py` ([guide](../../../../docs/artpipe/PEEL.md)), which starts its own drawing jobs, so this step holds no card itself. Every layer in character.json needs `take_off` with peel's fields `say`, `parts` and `under`, and `bare`, `beside`, `flat`, `rises`, `falls`, `shows` where they apply. A layer with `with` comes off together with the one it names and needs none.
layers/ID holds without_VIEW.png and, with `objects`, the thing alone as [shapes](../../../../docs/artpipe/SIX-SHAPES.md) names the files, masks/VIEW/ID.png what was seen of the layer, base/ the bald grey figure with the unchanged camera. undress.json lists the layers with what lies under each and all faults that were left open.
A thing that cannot be generated alone holds nothing up: its layer says why under `undrawn`, and the others go on. Every draft of a view lies on `drafts_VIEW.png` with what was measured on it as notes. No number refuses one, but a draft with skin where cloth goes on or the dummy comes out. When nobody looks, the first by order stands and `open` says so. A list made by `wardrobe` may grow: after every large layer the figure is searched for what no layer explains, and a new thing gets its own layer. A list somebody wrote is taken as it is.
The dummy is mid-grey. A figure that wears cloth in that very grey gets a darker one, and cloth that is still too near to it is named in `open`: it cannot be told from the dummy, look at it.
To take another draft or ask for more, use `--take` and `--again` of peel.py on `figure.json` in `work`, then start again with the same `work`: finished layers stay.

## Example brief

```json
{"goal": "undress", "character": "$character", "sheet": "$sheet", "body": "$body", "work": "output/six/example/_undress"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe undress --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `character` | `json` | Required | character.json with words, age, seed and the layers, outermost first. |
| `sheet` | `directory` | Required | The folder 1-sheet with view_000, 090, 180, 270 and camera.json. |
| `body` | `directory` or `file` | Required | body_000, 090, 180, 270.png: the grey body of this figure alone, through the same camera. Or body.npz, from which they are made. |
| `work` | `str` | Required | Folder under output/ where finished layers stay, so that a stopped run goes on. |
| `tries` | `int` · 1 to 8 | `1` | Rounds of new drawings for each view. No check asks for another one. |
| `objects` | `bool` | `true` | Also generate every thing alone and whole, and measure bands, hair and pieces on limbs. Off: only the undressed figure. |

## Outputs

Primary file `sheet.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `sheet.png` | `image` | Yes |
| `layers` | `directory` | Yes |
| `masks` | `directory` | Yes |
| `base` | `directory` | Yes |
| `undress.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `cv2`, `skimage` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 4000 | 600 | 3600 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models sam3

## Review

Look at every layer in sheet.png: nothing left of it, nothing else gone, the same person, no bare skin. Then at every thing alone: whole, the same from all sides. undress.json names the weak spots.

Use `./art describe undress --full` for integrity overrides.
