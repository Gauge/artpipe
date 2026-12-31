# scene3d

Place several GLB models in one scene, in a row or at given places.

model is the number of the model in models, from zero. at is [x, z] or [x, y, z] in metres with y up. With [x, z] the model stands on height zero, or on top of an earlier object when on names it, such as a jug on a table or a tree on terrain. turn is degrees around the vertical. height scales the model to metres, scale multiplies its size.
Textures, rigs and clips are kept. Clips get the object name in front. A model placed twice shares its data.
scene.json lists every object with its box and names pairs of boxes that overlap, which is normal for objects on uneven ground.
Example: `"place":[{"model":0,"at":[0,0],"name":"table"},{"model":1,"at":[0.2,0],"height":0.3,"on":"table"}]`

## Example brief

```json
{"goal": "scene3d", "models": ["$first", "$second"]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe scene3d --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `models` | list of `glb` | Required | The models to use. One can be placed many times. |
| `place` | `list` | `[]` | Objects {model, at, turn, scale, height, on, name}. Omit it to stand the models side by side. |
| `gap` | `num` · at least 0 | `0.2` | Space between models in a row, as a share of the widest. |
| `ground` | `num` · above 0 | `null` | Add a square floor with this side length in metres. |
| `ground_color` | `str` | `"#8A8A84"` |  |

## Outputs

Primary file `scene.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `scene.glb` | `glb` | Yes |
| `scene.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Render from above and from two sides. Check contact, scale and overlaps.

Use `./art describe scene3d --full` for integrity overrides.
