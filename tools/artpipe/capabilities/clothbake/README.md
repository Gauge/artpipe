# clothbake

Bake pinned triangle cloth against moving spheres into mesh frames and directional sprites.

Results vary from one input to the next. Look at each one before you use it.

Use metres, +Y up. The default unit grid runs left to right then top to bottom from (-0.5,1,0). Mesh indices are zero-based.
The position-based solver constrains triangle edges and projects free vertices off spheres. Pins stay fixed even during contact.
Stretch is peak positive fractional edge growth. Intersections count penetrating sphere-triangle pairs across exported frames. `shown_through` is the largest share of the visible cloth, in any picture of the sheet, where a sphere comes out through it. `solver: "newton"` is optional and `./art setup` does not install it. On Linux run `python3 -m venv packages/newton-cpu/.venv`, then `packages/newton-cpu/.venv/bin/pip install newton==1.9.0 warp-lang==1.20.1` (about 160 MB plus NumPy) in the project folder. Loop jump is peak last-to-first vertex distance in metres. `movement` is the furthest any point gets from its start, as a share of the cloth's size; a cloth pinned along its top with nothing but gravity hangs still, and the step warns.
Each sheet row holds one camera angle. Clips play once. Frames share one orthographic scale and centre.

## Example brief

```json
{"goal": "clothbake", "pins": [0, 4, 8], "proxies": [{"radius": 0.24, "centers": [[-0.3, 0.5, -0.32], [0.3, 0.5, 0.02]]}]}
```

## Options

See `./art describe clothbake --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `mesh` | `json` | Optional | JSON with vertices and triangles. Overrides grid. |
| `grid` | `list` | `[9, 9]` | Columns, rows, optional width and height in metres. |
| `pins` | `list` | Required | Fixed zero-based vertex indices. |
| `proxies` | `list` | `[]` | Spheres with radius and centers sampled uniformly over the clip. |
| `acceleration` | `list` | `[0, -9.81, 0]` | Metres per second squared. Gravity alone; a sideways part is a steady wind. |
| `frames` | `int` · at least 2 | `12` |  |
| `fps` | `int` · 1 to 1000 | `24` |  |
| `substeps` | `int` · at least 1 | `4` |  |
| `iterations` | `int` · at least 1 | `8` |  |
| `damping` | `num` · 0 to 1 | `0.01` | Velocity loss per substep. |
| `memory` | `num` · 0 to 1 | `0` | Pull back to the rest shape per substep. 0.02 keeps the cut of a wide skirt that would fall together. |
| `angles` | `list` | `[0, 45]` | Camera yaw degrees from +Z toward +X. |
| `elevation` | `num` · -80 to 80 | `0` | Camera height in degrees. Above 0 it looks down. |
| `size` | `int` · at least 2 | `96` |  |
| `max_stretch` | `num` · at least 0 | `null` |  |
| `max_intersections` | `int` · at least 0 | `null` |  |
| `max_shown_through` | `num` · 0 to 1 | `null` | Largest share of the visible cloth where a sphere may come out through it. |
| `max_loop_jump` | `num` · at least 0 | `null` |  |
| `color` | `str` | `null` | Cloth colour #rrggbb in the sheet. White without it, ready for tinting. |
| `draw_proxies` | `bool` | `false` | Also draw the spheres in the sheet, to show what the cloth meets. |
| `solver` | `str` · `"pbd"`, `"newton"` | `"pbd"` | Cloth solver: pbd (built-in position-based dynamics) or newton (Newton Style3D cloth on CPU; needs its own environment, see the guide). |

## Outputs

Primary file `cloth.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `cloth.json` | `json` | Yes |
| `sheet.png` | `image` | Yes |
| `25d.json` | `asset25d` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `fixed_indices` | Structural |
| `stretch` | <= `max_stretch` |
| `intersections` | <= `max_intersections` |
| `shown_through` | <= `max_shown_through` |
| `loop_jump` | <= `max_loop_jump` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `trimesh`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Watch the sheet at the requested fps. Check proxy crossings, pin drift, edge-on visibility and wrap displacement.

Use `./art describe clothbake --full` for integrity overrides.

## Known issues

- Fast motion or tight clearance can still produce triangle intersections; check collision counts in the report.
- Thin or loosely constrained panels can over-stretch for stiff fabrics such as canvas.
