# meshsplit

Split a GLB into named parts by loose piece, by material, or by a cutting plane.

parts.glb holds all parts in place as separate named nodes, ready for meshparts (colour, scale, swap) or rig rigid_parts. pieces/00.glb onwards hold each part alone, in the same place, for scene3d or export. parts.json lists name, file, triangles and size, largest first.
A generated model is often one connected skin, and loose then gives a single part. Use plane, or material when it has several.
plane gives Low and High. A cap covers the cut and needs a closed model.

## Example brief

```json
{"goal": "meshsplit", "input": "$glb"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe meshsplit --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required |  |
| `by` | `str` · `"loose"`, `"material"`, `"plane"` | `"loose"` |  |
| `max_parts` | `int` · 1 to 256 | `16` | Loose pieces beyond this count join the last part, smallest first. |
| `axis` | `str` · `"x"`, `"y"`, `"z"` | `"y"` | Cutting direction for plane, glTF axes with y up. |
| `at` | `num` · 0 to 1 | `0.5` | Place of the cut along the axis, 0 is the low end of the model. |
| `cap` | `bool` | `true` | Close the cut faces. |

## Outputs

Primary file `parts.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `parts.glb` | `glb` | Yes |
| `pieces` | `directory` | Yes |
| `parts.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | Unknown | 4 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Colour the parts and look at the borders. Check that no part is only a sliver.

Use `./art describe meshsplit --full` for integrity overrides.
