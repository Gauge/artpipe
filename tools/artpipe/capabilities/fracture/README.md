# fracture

Cut closed props into seeded Voronoi fragments and bake rigid GLB motion.

Install with `./art setup --tools fracture` (Linux x86-64). Use closed static GLBs. Run an open model through meshfix first, with solid:true if holes remain. Each solid fractures separately. Amber triangles are cuts, also listed by zero-based triangle index in fracture.json. Outer triangles keep the colour picture of the model, all pictures on one sheet. A model without one gives its material colours as vertex colours. Tracks are ballistic with independent rotations, without collisions. Rest error samples both directions at exterior vertices and triangle centres in metres. Volume error is relative to initial volume.

## Example brief

```json
{"goal": "fracture", "input": "$glb", "cells": 5}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe fracture --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required |  |
| `cells` | `int` · at least 2 | `6` | Sites per closed connected solid. |
| `frames` | `int` · at least 2 | `24` |  |
| `fps` | `num` · above 0 | `24` |  |
| `speed` | `num` · at least 0 | `1` | Outward velocity in m/s. |
| `spin` | `num` | `2` | Angular speed in radians/s. |
| `gravity` | `num` | `0` | Downward acceleration in metres per second squared. |
| `max_rest_error` | `num` · at least 0 | `null` |  |
| `max_volume_error` | `num` · at least 0 | `null` |  |

## Outputs

Primary file `fragments.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `fragments.glb` | `glb` | Yes |
| `fracture.json` | `meshinfo` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `reconstruction` | Structural |
| `rest_error` | <= `max_rest_error` |
| `volume_error` | <= `max_volume_error` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `trimesh`, `scipy`, `rtree`, `PIL` |
| Solid | Yes |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect interior labels and the rest frame before playing the GLB at fps. Check thin slivers and intersecting pieces.

Use `./art describe fracture --full` for integrity overrides.
