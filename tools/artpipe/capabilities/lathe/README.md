# lathe

Turn a profile into an editable solid prop.

Supply profile ([[height,radius], ...] spanning 0 to 1) or parts (lathe, band, bosses, tube entries with optional materials). Example multi-part profiles are in workflows/artpipe/lathe-vase.json, lathe-flask.json, and lathe-lantern.json. The shape option is deprecated for one release. Use hex RGB for material colors (neutral grey/white defaults). The editable Blender source stays in the run. The review bundle includes the GLB.

## Example brief

```json
{"goal": "lathe", "profile": [[0, 0.16], [0.35, 0.31], [0.7, 0.1], [0.9, 0.11], [1, 0.09]]}
```

## Options

See `./art describe lathe --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `profile` | `list` | `null` | Revolved [height,radius] pairs spanning height 0 to 1 with positive radii. |
| `parts` | `list` | `null` | Multi-part geometry list of lathe, band, bosses, and tube objects. Each part accepts at [x,y,z] in height units and axis [x,y,z] for the direction of local Z. Defaults are [0,0,0] and [0,0,1]. Tube sides default to at least 12, keeping each flat within 0.5% of height. Set sides on the tube to override with an integer of at least 12. |
| `materials` | `object` | `null` | Optional named material overrides with color, name, metallic, roughness, and emission. A named color takes precedence over body, metal or glow. |
| `height` | `num` | `0.5` | Positive height in metres. |
| `sides` | `int` · 8 to 96 | `40` |  |
| `body` | `str` | `"#808080"` |  |
| `metal` | `str` | `"#B0B0B0"` |  |
| `glow` | `str` | `"#FFFFFF"` |  |
| `shape` | `str` · `"vase"`, `"flask"`, `"lantern"`, `"custom"` | `null` | Deprecated; supply profile or parts directly (see workflows/artpipe/lathe-vase.json, lathe-flask.json, lathe-lantern.json). |

## Outputs

Primary file `prop.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `prop.glb` | `glb` | Yes |
| `mesh.json` | `meshinfo` | No |
| `prop.blend` | `blend` | No |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |
| Solid | Yes |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 8 | 3 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check scale, silhouette and the ground pivot.

Use `./art describe lathe --full` for integrity overrides.
