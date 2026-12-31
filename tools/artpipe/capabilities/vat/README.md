# vat

Encode a static GLB sequence as linear RGB16 position and normal textures.

Use baked static triangle GLBs in metres with matching node order, indices and winding. Include a stable _ID vertex attribute to detect permutations that leave indices unchanged. Normals are generated if absent. lookup.glb flattens geometry to world space and replaces materials. Sample linear PNGs at _VAT_UV plus frame / frames along V, top left origin, nearest, no mipmaps. Decode XYZ with mix(min,max,position) and normalize(normal*2-1). vat.json records texture layout, timing, bounds and measured errors over all frames. Add "exchange":["abc","usd","usdz"] for Blender geometry caches from the original positions. Each cache is reopened and measured at every input frame in exchange.json. Only positions and triangles are transferred.

## Example brief

```json
{"goal": "vat", "meshes": ["$first", "$second"], "fps": 12}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe vat --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `meshes` | list of `glb` | Required | Ordered frames with identical indexed topology. |
| `fps` | `num` · above 0 | `24` |  |
| `width` | `int` · at least 1 | `2048` | Maximum texture row length in vertices. |
| `max_error` | `num` · at least 0 | `null` | Maximum Euclidean position error in metres. |
| `max_degrees` | `num` · at least 0 | `null` | Maximum normal error in degrees. |
| `exchange` | `list` | `[]` | Extra baked geometry caches. Choose abc (Alembic), usd or usdz. |

## Outputs

Primary file `lookup.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `lookup.glb` | `glb` | Yes |
| `position.png` | `image` | Yes |
| `normal.png` | `image` | Yes |
| `vat.json` | `vat` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `roundtrip` | Structural |
| `max_error` | <= `max_error` |
| `max_degrees` | <= `max_degrees` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `cv2` |
| Solid | No |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect against source frames at fps with linear data sampling and no texture compression.

Use `./art describe vat --full` for integrity overrides.
