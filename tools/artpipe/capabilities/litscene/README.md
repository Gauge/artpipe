# litscene

Check sprite contact and cast shadows on a neutral plane.

Provide a sprite or a 25d.json package and frame index. Optional tangent normals use +Y up. Check the grounded pivot by comparing lit.png with unshadowed.png under the same light. Set height in metres for the visible crop and yaw in degrees.

## Example brief

```json
{"goal": "litscene", "input": "$sprite"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe litscene --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` or `asset25d` | Required |  |
| `normal` | `image` | Optional |  |
| `camera` | `list` | `[3, 3, 6]` |  |
| `target` | `list` | `[0, 0.6, 0]` |  |
| `span` | `num` | `3` |  |
| `light` | `list` | `[-3, 5, 2]` |  |
| `energy` | `num` · at least 0 | `3` |  |
| `ambient` | `num` · at least 0 | `0.35` |  |
| `size` | `list` | `[384, 288]` |  |
| `samples` | `int` · at least 1 | `8` |  |
| `cutoff` | `num` · 0 to 1 | `0.5` |  |
| `height` | `num` · at least 0.001 | `null` |  |
| `frame` | `int` · at least 0 | `0` |  |
| `pivot` | `list` | `null` |  |
| `yaw` | `num` | `0` |  |

## Outputs

Primary file `lit.png` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `lit.png` | `image` | Yes |
| `unshadowed.png` | `image` | Yes |
| `25d.json` | `asset25d` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 8 | 5 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check the feet for gaps, shadow direction and normal orientation.

Use `./art describe litscene --full` for integrity overrides.
