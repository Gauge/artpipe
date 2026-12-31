# light_split

Split a picture or existing layer stack into albedo, shading, highlights and surface maps.

A picture that fills its canvas is split by Marigold (intrinsic images and normals, on CUDA with torch, transformers, Diffusers Marigold pipelines and marigold weights, 45 to 140 s and 7000 MiB VRAM): paint in the albedo, light and cast shadows in the shading, reflections and lamps in the highlight. Marigold's licence has use conditions. When it is missing the run stops before any work. Without it, cut the subjects out first, or name engine cpu, which leaves such a picture unsplit, with a warning. Cut-outs and layersets use the CPU split with bevel normals and the automatic light fit. All maps are estimates. A single picture is one layer. Use an existing layerset for separate surfaces, shadow plates and figure groups. Pass flatlit.json to relight.

## Example brief

```json
{"goal": "light_split", "input": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe light_split --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Optional | A picture to split as one layer. Supply exactly one of input or layerset. |
| `layerset` | `layerset` | Optional | A layer stack to split. Keeps layer names, groups and draw order. Supply exactly one of input or layerset. |
| `engine` | `str` · `"auto"`, `"cpu"`, `"marigold"` | `"auto"` | auto goes by the picture alone: marigold when it fills its canvas, cpu for a cut-out or a layerset. When Marigold is missing the run stops before any work. marigold reads albedo, shading and normals from the picture with a model whose licence allows commercial use only under conditions. cpu needs no model and leaves a picture that fills its canvas unsplit. |

## Outputs

Primary file `flatlit.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `flatlit.json` | `json` | Yes |
| `composite.png` | `image` | Yes |
| `source.png` | `image` | Yes |
| `layers.psd` | `psd` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 4096 | 256 | 45 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check albedo for baked shadows and highlights. Compare the composite against the source and inspect the fitted light facts in flatlit.json.

Use `./art describe light_split --full` for integrity overrides.
