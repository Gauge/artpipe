# meshimport

Turn an OBJ, FBX, STL, PLY, USD or glTF file into the self-contained GLB that every 3D step takes.

Materials, UVs, rig and clips come along when the format has them. OBJ reads its MTL file and textures from the same folder. STL and PLY carry no materials. STL has no unit and is often in millimetres, so check the size in import.json and use scale or height.
OBJ is read with Y up, STL and PLY with Z up. Set up if the model lies down.
Next steps: meshfix for holes and loose bits, meshprep for UVs and a triangle budget, rig for a figure.

## Example brief

```json
{"goal": "meshimport", "input": "$part"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe meshimport --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `model` | Required | OBJ, FBX, STL, PLY, USD, USDA, USDC, USDZ, glTF or GLB. Keep material and texture files beside it. |
| `height` | `num` · above 0 | `null` | Scale the model to this height in metres. Omit it to keep the size in the file. |
| `scale` | `num` · above 0 | `1` | Multiply the size, such as 0.001 for a file in millimetres. |
| `up` | `str` · `"y"`, `"z"` | `null` | The axis that points up in an OBJ, STL or PLY file, if the model comes out lying down. |
| `ground` | `bool` | `true` | Move the model so that it stands on the origin, centred. |

## Outputs

Primary file `model.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `model.glb` | `glb` | Yes |
| `import.json` | `json` | Yes |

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

Check size, up direction and materials in a four-view dirsprite.

Use `./art describe meshimport --full` for integrity overrides.
