# dress_stack

Fit a layered outfit to a rig and inspect the dressed poses.

Results vary from one input to the next. Look at each one before you use it.

Step 6 of the character command. The input is read only. A failed piece is listed in step.json and the remaining pieces continue. Finished support fits are cached under work.

## Example brief

```json
{"goal": "dress_stack", "character": "$character", "work": "output/six/example/_dress"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe dress_stack --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `labels` | `directory` | Optional | Registered dressed label folder with ANGLE/ID.png masks in sheet coordinates. |
| `drawings` | `directory` | Optional | Replacement 2-layers folder with complete registered views and optional dressed labels. |
| `character` | `json` | Required | Staged character with the sheet, layers, model, rig and available raw shapes. |
| `work` | `str` | Required | Persistent cache under output/. |

## Outputs

Primary file `report.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `report.json` | `json` | Yes |
| `objects` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `cv2`, `trimesh`, `skimage` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 14000 | 5000 | 5400 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Compare the turn and the checked poses against the sheet. Inspect open layers before accepting.

Use `./art describe dress_stack --full` for integrity overrides.
