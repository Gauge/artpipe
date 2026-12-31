# glbmaps

Take the texture maps out of a GLB as PNG files, or put edited maps back into it.

Without a map input the step only reads. It writes base_color.png, normal.png, orm.png and emissive.png for the chosen material. A map the material does not have comes out as one flat colour with the same look and is listed under flat in maps.json. maps.json also lists every material with its maps and sizes. model.glb is then a copy of the input.
With one or more map inputs it writes the same model with those maps replaced. Mesh, UVs, rig, clips and all other materials stay as they are. A new map must keep the UV layout of the old one. Any size works, so an upscaled map fits.
Upscale the colours of a model: `{"steps":[{"id":"maps","kind":"glbmaps","input":"input/prop.glb"},{"id":"big","kind":"upscale","input":"@maps/base_color.png","scale":2},{"id":"out","kind":"glbmaps","input":"input/prop.glb","base_color":"@big"}]}`
A map for a slot the material did not have is added. The mesh needs UVs for that. KTX2 textures cannot be read here.

## Example brief

```json
{"goal": "glbmaps", "input": "$glb"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe glbmaps --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `glb` | Required |  |
| `base_color` | `image` | Optional | New colour map for the chosen material. |
| `normal` | `image` | Optional | New tangent normal map, +Y up. |
| `orm` | `image` | Optional | New packed map: red occlusion, green roughness, blue metallic. |
| `emissive` | `image` | Optional | New glow map. |
| `material` | `str` | `null` | Material name. Omit it to use the material that covers the most triangles. |

## Outputs

Primary file `model.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `model.glb` | `glb` | Yes |
| `base_color.png` | `image` | Yes |
| `normal.png` | `image` | Yes |
| `orm.png` | `image` | Yes |
| `emissive.png` | `image` | Yes |
| `maps.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Render the result from several sides and check the UV seams.

Use `./art describe glbmaps --full` for integrity overrides.
