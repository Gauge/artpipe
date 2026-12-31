# greybody

Find the grey body under the clothes of a drawn figure from its four dressed views.

Results vary from one input to the next. Look at each one before you use it.

Give the folder 1-sheet of a character and its character.json. A grown figure is generated again from four sides in a tight plain grey suit by `tools/artpipe/bodysuit.py`, which starts its own drawing jobs, so this step holds no card itself. Only the outline of each drawing is kept: the suit becomes one even grey, and the raw drawing is deleted.
The shared body of `basemesh` is then fitted to the four outlines, about four minutes on the processor. The clothes are its upper limit.
How deep the body is comes from both dressed sides, height by height: about 30 mm inside a tunic or shirt, 20 mm inside trousers alone. Hair, hands, belts and other loose layers of character.json (form band, or hard without a form) do not count, a layer of form close lies on the skin. greybody.json gives the gaps reached in front and behind as `inside_mm`.
With `"trunk": "block"` in character.json nothing is generated. A short or big-headed figure gets a closed block from neck to knees, with a plain egg as its head, and arms and lower legs from the dressed outline.
body.npz holds points, faces, weights, joints and joint_places. body_, trunk_ and arm_VIEW.png are its pictures for `undress`, through camera.json. That is the camera of the sheet, moved for a side whose drawing stands elsewhere. In front a tail or wings are left out unless the drawing shows them there.
greybody.json gives the distance to the drawings in percent of the height and what stands out of the clothes. Small faults are listed under `open` and do not stop the step. It stops when the front or both sides cannot be generated, and when no body fits.
Finished drawings stay in `work`, so a stopped run goes on. For adults only.

## Example brief

```json
{"goal": "greybody", "character": "$character", "sheet": "$sheet", "work": "output/six/example/_greybody"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe greybody --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `character` | `json` | Required | character.json with id, words, age, seed, trunk (own or block) and layers with name, kind and form. |
| `sheet` | `directory` | Required | The folder 1-sheet with view_ and cut_000, 090, 180, 270.png and camera.json. |
| `work` | `str` | Required | Folder under output/ where finished drawings stay, so that a stopped run goes on. |
| `seeds` | `int` · 1 to 4 | `2` | Drawings per view and round. The front gets one more. |

## Outputs

Primary file `sheet.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `sheet.png` | `image` | Yes |
| `body.npz` | `file` | Yes |
| `camera.json` | `json` | Yes |
| `greybody.json` | `json` | Yes |
| `body_000.png` | `image` | Yes |
| `body_090.png` | `image` | Yes |
| `body_180.png` | `image` | Yes |
| `body_270.png` | `image` | Yes |
| `trunk_000.png` | `image` | Yes |
| `trunk_090.png` | `image` | Yes |
| `trunk_180.png` | `image` | Yes |
| `trunk_270.png` | `image` | Yes |
| `arm_090.png` | `image` | Yes |
| `arm_270.png` | `image` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 3000 | 60 | 900 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models mpfb2, mediapipe-figure, hand_landmarker, sam3

## Review

Look at sheet.png: the body stands inside the clothes in every view, hands, feet and head lie on those of the picture, and its surface is plain.

Use `./art describe greybody --full` for integrity overrides.
