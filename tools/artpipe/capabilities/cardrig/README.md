# cardrig

Bind strokes or alpha cards to an armature and render registered action passes.

Run `./art run workflows/artpipe/cardrig.json`. Choose a rig template or a skinned GLB from `rig` or `retarget`.
Use Blender world XYZ metres (+Z up). Cards face −Y. Set bone, center and size [width,height] for each rigid card.
Give image (zero-based index into images), or stroke (normalized top-left points), color (#RRGGBB) and width (fraction of shorter side).
For templates or static rigs set keys [bone, frame, local X°, Y°, Z°]. Turn Z to swing a card of an upright bone in the picture, X for a bone that points sideways, Y only twists it. Frame numbers start at zero. For animated GLBs choose clip or omit for the first.
The skinned GLB contains only cards and their armature. Use it with `dirsprite` for more views.
Albedo, camera normals and linear depth share the color atlas layout. See dirsprite.json for depth range.

## Example brief

```json
{"goal": "cardrig", "template": [{"name": "base", "parent": null, "head": [0, 0, 0], "tail": [0, 0, 1]}, {"name": "tip", "parent": 0, "head": [0, 0, 1], "tail": [0, 0, 2]}], "cards": [{"bone": "base", "center": [0, 0, 0.5], "size": [0.38, 1.12], "stroke": [[0.5, 0.02], [0.32, 0.58], [0.5, 0.98]], "color": "#258E83", "width": 0.36}, {"bone": "tip", "center": [0, -0.01, 1.5], "size": [0.8, 1.08], "stroke": [[0.5, 0.98], [0.18, 0.57], [0.5, 0.1], [0.82, 0.57], [0.5, 0.98]], "color": "#E89843", "width": 0.14}], "keys": [["tip", 0, 0, 0, -25], ["tip", 2, 10, 0, 30], ["tip", 4, 0, 0, -25]], "size": 96, "samples": 6}
```

## Options

See `./art describe cardrig --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `rig` | `glb` | Optional |  |
| `images` | list of `image` | Optional |  |
| `template` | `list` | `null` |  |
| `cards` | `list` | Required |  |
| `keys` | `list` | `null` |  |
| `clip` | `str` | `null` |  |
| `fps` | `int` · 1 to 1000 | `12` |  |
| `size` | `int` · 8 to 16384 | `128` |  |
| `samples` | `int` · at least 1 | `8` | Smoothness of edges and light. Each counts as 16 rays per pixel. |
| `angle` | `num` | `0` |  |
| `elevation` | `num` · -90 to 90 | `0` |  |

## Outputs

Primary file `cards.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `cards.glb` | `glb` | Yes |
| `atlas.png` | `image` | Yes |
| `atlas.json` | `atlas` | Yes |
| `dirsprite.json` | `dirsprite` | Yes |
| `albedo.png` | `image` | Yes |
| `normal.png` | `image` | Yes |
| `depth.png` | `image` | Yes |
| `preview.webp` | `image` | Yes |
| `25d.json` | `asset25d` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Check joints, alpha edges, card overlap, clip timing and tilted views.

Use `./art describe cardrig --full` for integrity overrides.
