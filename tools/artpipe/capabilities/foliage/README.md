# foliage

Build wind-weighted foliage cards with a distant cylindrical impostor.

One plane for a flat clump or multiple planes crossed at the stem. Trim follows alpha by horizontal bands. Bend tilts normals outward and up. COLOR_1.r is wind amplitude from root to tip, COLOR_0 stays white. Use lod.json to crossfade in metres and turn the distant quad toward the camera. The sample function in lod.py returns yaw, UV offsets and complementary weights. GLB viewers show one level at a time.

## Example brief

```json
{"goal": "foliage", "input": "$plant"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe foliage --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required |  |
| `height` | `num` | `1` |  |
| `planes` | `int` · at least 1 | `2` |  |
| `segments` | `int` · at least 1 | `6` |  |
| `trim` | `bool` | `true` |  |
| `cutoff` | `num` · 0 to 1 | `0.5` |  |
| `bend` | `num` · 0 to 1 | `0.45` |  |
| `wind_power` | `num` | `1.5` |  |
| `transition` | `list` | `[8, 12]` |  |
| `views` | `int` · 3 to 32 | `8` |  |
| `size` | `int` · 8 to 2048 | `64` |  |
| `samples` | `int` · 1 to 256 | `32` |  |

## Outputs

Primary file `foliage.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `foliage.glb` | `glb` | Yes |
| `distant.glb` | `glb` | Yes |
| `albedo.png` | `image` | Yes |
| `impostor.json` | `impostor` | Yes |
| `lod.json` | `lod` | Yes |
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

Check stem anchoring, wind weights, alpha coverage and directional silhouettes.

Use `./art describe foliage --full` for integrity overrides.
