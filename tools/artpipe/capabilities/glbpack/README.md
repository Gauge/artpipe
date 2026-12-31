# glbpack

Pack a GLB and optionally export and reimport models or motion caches.

Runs gltfpack and verifies the packed GLB. Add exchange like ["usd","usdz","fbx","abc","stl"] to export from the original GLB and inspect the reopened files in exchange.json. Blender samples the first clip. Keep usd/model.usd together with its textures. STL saves the first pose in mm with scale.json and sampled wall and shell checks. For VRM 1.0 supply an already skinned humanoid, authors and explicit license metadata. See docs/artpipe/GLBCHECK.md for field examples, supported rigs and losses.

## Example brief

```json
{"goal": "glbpack", "input": "$mesh", "compression": "meshopt"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe glbpack --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required | Source self-contained glTF 2.0 (.glb) file. |
| `compression` | `str` · `"meshopt"`, `"none"` | `"meshopt"` | Use EXT_meshopt_compression + KHR_mesh_quantization ('meshopt') or quantization only ('none'). |
| `level` | `str` · `"normal"`, `"high"` | `"high"` | Meshopt compression level: normal (-c) or high (-cc). |
| `quantize` | `bool` | `true` | Enable KHR_mesh_quantization vertex quantization (required for meshopt). |
| `pos_bits` | `int` · 1 to 16 | `14` | Quantization bits for vertex positions (default 14). |
| `tex_bits` | `int` · 1 to 16 | `12` | Quantization bits for texture coordinates (default 12). |
| `nrm_bits` | `int` · 1 to 16 | `8` | Quantization bits for normals and tangents (default 8). |
| `col_bits` | `int` · 1 to 16 | `8` | Quantization bits for vertex colors (default 8). |
| `simplify_ratio` | `num` · 0.01 to 1.0 | `null` | Optional target triangle ratio (0.01..1.0) for mesh simplification. |
| `simplify_error` | `num` · 0.0 to 1.0 | `0.01` | Maximum relative geometric error allowed during simplification. |
| `keep_nodes` | `bool` | `false` | Preserve named scene nodes (-kn). |
| `keep_materials` | `bool` | `false` | Preserve named materials without merging (-km). |
| `keep_extras` | `bool` | `false` | Preserve glTF extras metadata (-ke). |
| `max_triangles` | `int` · at least 1 | `null` | Optional maximum triangle budget enforced by glbcheck. |
| `exchange` | `list` | `[]` | Extra files from the original GLB. Choose usd, usdz, abc (Alembic), fbx, vrm or stl. |
| `stl_scale` | `num` · at least 0.0 | `null` | Positive uniform multiplier before conversion from metres to millimetres. Defaults to 1. |
| `vrm` | `object` | `null` | VRM 1.0 name, authors, licenseUrl and optional bones mapping VRM roles to joint names. |
| `allow_open` | `bool` | `false` | Allow new open edges. Openings the source already has are always allowed. |

## Outputs

Primary file `packed.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `packed.glb` | `glb` | Yes |
| `glbcheck.json` | `glbcheck` | No |
| `glbpack.json` | `glbpackinfo` | No |

## Checks

| Check | Requirement |
| --- | --- |
| `glbcheck_ok` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |
| Commands | `gltfpack` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 512 | 16 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect silhouette, UV seams, shading normals and animation playback in a loader supporting KHR_mesh_quantization and EXT_meshopt_compression.

Use `./art describe glbpack --full` for integrity overrides.

## Known issues

- STL wall-thickness estimates are unreliable where multiple shells overlap.
- Optional gltfpack compression omits custom region masks; keep the uncompressed GLB for further editing.
- VRM export defaults to personal non-profit metadata when commercialUsage is omitted and adds no facial or spring bindings of its own.
