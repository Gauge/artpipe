# mapatlas

Pack registered sprite maps using one albedo trim and UV layout.

Supply equal-length lists of registered images. Albedo alpha defines the crop. Normal is tangent-space, ORM is occlusion/roughness/metallic and emissive uses sRGB. Depth accepts 8 or 16 bit grayscale. Extrude repeats edge pixels before blank padding. UV bounds use top-left origin and exclude the border. Pivot uses untrimmed coordinates.
Normal pages use RGBA. RGB inputs get opaque alpha and RGBA inputs retain their coverage.

Use `pack` to copy raw channels in output RGB(A) order, e.g. `["orm.b","!orm.g","normal.r",1]`. Prefix ! to invert (including normal.g for opposite Y), or use a constant 0..1. `pack_space` declares interpretation only. Use 8-bit sources. Every atlas page gets a matching packed image. Use albedo and any supplied map names.

## Example brief

```json
{"goal": "mapatlas", "albedo": ["$color"], "normal": ["$normal"]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe mapatlas --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `albedo` | list of `image` | Required |  |
| `normal` | list of `image` | Optional |  |
| `depth` | list of `image` | Optional |  |
| `orm` | list of `image` | Optional |  |
| `emissive` | list of `image` | Optional |  |
| `max_size` | `list` | `[2048, 2048]` |  |
| `trim` | `bool` | `true` |  |
| `trim_alpha` | `int` · 0 to 254 | `0` |  |
| `extrude` | `int` · at least 0 | `2` |  |
| `padding` | `int` · at least 0 | `1` |  |
| `pivot` | `list` | `[0.5, 1]` |  |
| `pixels_per_unit` | `num` | `null` | Positive pixels per world unit. |
| `normal_y` | `str` · `"up"`, `"down"` | `"up"` |  |
| `encoding` | `str` · `"linear"`, `"inverse"`, `"relative"` | `"relative"` |  |
| `near` | `int` · `0`, `1` | `1` |  |
| `pack` | `list` | `null` | Three or four RGB/RGBA channel selectors (from albedo and supplied optional roles) or constants 0..1. |
| `pack_space` | `str` · `"linear"`, `"srgb"` | `"linear"` | Interpretation of copied channels. |

## Outputs

Primary file `atlas.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `atlas.json` | `atlas` | Yes |
| `pages` | `directory` | Yes |
| `25d.json` | `asset25d` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 128 | 8 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect every page for matching corners and edge bleed at the intended mip scale.

Use `./art describe mapatlas --full` for integrity overrides.

## Results

- 6/6 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/mapatlas/showcase.json`).
