# damage

Stamp approved decals into cumulative intact, worn and broken maps across facings.

`./art run workflows/artpipe/damage.json` stamps a chip on a small wall tile. Supply 8-bit images per facing, e.g. `@lit/albedo.png` and `@lit/roughness.png` for roles `["albedo","roughness"]`. Output maps use straight RGBA and write `{intact,worn,broken}/<facing>/<role>.png` plus `mask.png`. Normal maps use tangent space.

Each stamp uses `[u,v,width,height]` from the top left of the full image or tracked part. `paint` blends RGB by decal alpha inside visible pixels. `erase` reduces alpha across maps. Indices start at zero. Worn stamps run first and persist into broken. Supply corresponding parts and pivots for each view. Check per-map differences and cumulative masks in `damage.json`, especially views with no changed pixels.

## Example brief

```json
{"goal": "damage", "images": ["$base"], "decals": ["$mark"], "stamps": [{"state": "worn", "uv": [0.2, 0.2, 0.5, 0.4], "paint": {"albedo": 0}}, {"state": "broken", "uv": [0.4, 0.4, 0.6, 0.6], "erase": 0}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe damage --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `images` | list of `image` | Required | One registered set per facing, flattened in roles order; length must be a multiple of roles. |
| `decals` | list of `image` | Required |  |
| `roles` | `list` | `["albedo"]` | Nonempty distinct list starting with albedo, then optional normal, height, ao, roughness, orm, emissive, rim. |
| `stamps` | `list` | Required | Nonempty list. Each entry has state (worn or broken), uv ([u,v,width,height] in [0,1] with positive width/height inside [0,1]) and either paint (nonempty role-to-decal-index map) or erase (decal index). |
| `parts` | `list` | `null` | One integer [x,y,width,height] rectangle (x,y >= 0, width,height >= 1) per facing. |
| `pivots` | `list` | `null` | Normalized [x,y] in [0,1] per facing. |
| `normal_y` | `str` · `"up"`, `"down"` | `null` | Supply exactly when normal is in roles. |

## Outputs

Primary file `damage.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `damage.json` | `damage` | Yes |
| `25d.json` | `asset25d` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `untouched` | Structural |
| `registered` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Check decal registration, erased edges and untouched pixel counts for each facing.

Use `./art describe damage --full` for integrity overrides.

## Results

- 3/3 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/damage/showcase.json`).
