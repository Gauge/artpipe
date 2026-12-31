# collision

Fit convex hulls or primitives to a static GLB.

Install with `./art setup --tools collision` (Linux x86-64). Use self-contained triangle meshes. Each connected part is fitted in world space. An open part gets one hull if that fits (a sheet, a leg without caps), else up to 16, so a room stays hollow. Its coverage counts surface, not volume. Volume coverage estimates the fraction of source volume inside its fitted hulls, weighted by part volume. The hull volume ratio divides summed hull volume by summed source volume, counting overlaps. Maximum deviation estimates bidirectional surface distance in metres, including hull seams. Both measurements use seeded sampling. Primitive GLB meshes approximate the analytic fits in JSON.

## Example brief

```json
{"goal": "collision", "input": "$glb", "mode": "convex"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe collision --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required |  |
| `mode` | `str` · `"convex"`, `"box"`, `"sphere"`, `"capsule"` | `"convex"` |  |
| `threshold` | `num` · > 0, ≤ 1 | `null` | CoACD concavity tolerance, positive. Defaults to 0.05. |
| `max_hulls` | `int` · at least 1 | `null` | CoACD limit per connected part. |
| `samples` | `int` · at least 1 | `2048` | Volume and surface samples per part. |
| `min_coverage` | `num` · 0 to 1 | `null` |  |
| `max_deviation` | `num` · at least 0 | `null` | Metres. |

## Outputs

Primary file `collision.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `collision.glb` | `glb` | Yes |
| `collision.json` | `collision` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `hulls` | Structural |
| `volume_coverage` | >= `min_coverage` |
| `max_deviation` | <= `max_deviation` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `trimesh`, `rtree`, `scipy` |
| Solid | Yes |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Overlay hulls in world space. Check gaps, thin parts and filled cavities.

Use `./art describe collision --full` for integrity overrides.
