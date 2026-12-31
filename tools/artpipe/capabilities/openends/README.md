# openends

Open the closed ends of a cuff, sleeve, boot or trouser leg, so that a limb goes through a thin wall.

Results vary from one input to the next. Look at each one before you use it.

Install with `./art setup --tools fracture` (Linux x86-64). The outside keeps its shape and colours; only what lies in the way of the limb is cut out. The new inner wall gets the darkened mean colour. Ends that are open already stay as they are, also when the wall is thicker. A cut that would tear other holes is refused.
For a sealed neck give neckline with rows [[0,0.3,0.7],[0.25,0.5,0.5]] and depth 0.65, measured on the actual drawings. Rows give distance down, left edge and right edge as fractions of the tight front box. Depth is the fraction from the front to the back edge of the neck in profile. The cut must open one new passage.

## Example brief

```json
{"goal": "openends", "input": "$glb", "ends": "both", "height": 270}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe openends --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required | One closed model in its own straight position: the limb runs up and down. |
| `ends` | `str` · `"both"`, `"top"`, `"bottom"` | `"both"` | Where the limb goes in or out. |
| `height` | `num` · 0 to 3000 | `0` | Real height of the object in millimetres. 0: the model is in metres. |
| `wall` | `num` · 0.5 to 30 | `3` | Wall in millimetres where the model is solid. A model that is hollow already keeps its own wall. |
| `neckline` | `object` | `{}` | Optional opening in a hollow garment. Set ends=top and give rows and depth from the drawing. |

## Outputs

Primary file `open.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `open.glb` | `glb` | Yes |
| `surface.glb` | `glb` | Yes |
| `openends.json` | `json` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `open` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `trimesh`, `PIL`, `skimage` |
| Solid | Yes |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2500 | 20 | 40 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Look into both ends: the way is free, the rim is even, the wall is thin and has no holes.

Use `./art describe openends --full` for integrity overrides.
