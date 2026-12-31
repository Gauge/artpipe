# atlasmips

Generate coverage-preserving mip levels from atlas, atlaspack or one image.

Pass @atlas or @pack for a single image or packed atlas metadata, including multiple pages.
Supply normal as an ordered list to filter registered normals. Keep enough padding for the lowest intended level.
Color filters in premultiplied space. Coverage correction is per page, with ties and tiny levels limiting precision. A warning and mixed_frames in mips.json name the first level at which neighbouring frames run into each other.
The base images stay unchanged. Read dimensions and measured coverage from mips.json.

## Example brief

```json
{"goal": "atlasmips", "input": "$atlas"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe atlasmips --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `atlas` or `image` | Required |  |
| `normal` | list of `image` | Optional | One aligned RGB tangent-normal page per albedo page. |
| `cutoff` | `int` · 1 to 255 | `128` | Visible when alpha byte >= cutoff. NumPy BSD-3-Clause. No weights, CPU, 0 VRAM, 2.5–4.5 s for three levels with normals. |
| `levels` | `int` · at least 1 | `null` | Maximum number of reduced levels. |

## Outputs

Primary file `mips.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `mips.json` | `json` | Yes |
| `levels` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 512 | 4 | 4 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect fine features, atlas gutters, alpha coverage and normal direction at the smallest usable level.

Use `./art describe atlasmips --full` for integrity overrides.
