# finish

Sharpening, grain and colour of a picture on the processor. A strength you do not name does nothing.

The last step of [a picture](../../../../docs/artpipe/workflows/how-a-picture-is-made.md), after every repair and enlargement: a later generation pass can replace those changes. Name only what the picture lacks. With nothing named the pixels stay exactly as they are.

The order is fixed: exposure, warmth, contrast, saturation, sharpening, grain. Sharpening and grey grain change brightness only, so no coloured rims appear. Transparency is kept. The seed fixes the grain. `finish.json` lists what was applied, the mean change and the share of pixels at pure black and pure white before and after. When that share grows, lower exposure.

Works at the size of the picture: grain and radius are pixels of the delivered file, so resize first. 8-bit RGB.

## Example brief

```json
{"goal": "finish", "input": "$image", "sharpen": 0.4, "saturation": 0.05}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe finish --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | The picture to finish. |
| `sharpen` | `num` · 0 to 3 | `0` | Strength of the sharpening of edges and fine lines. Too much gives bright rims. |
| `sharpen_radius` | `num` · 0.3 to 10 | `1` | Width in pixels of what sharpen acts on: small for texture, large for local contrast. Does nothing without sharpen. |
| `grain` | `num` · 0 to 0.3 | `0` | Spread of the film grain as a share of white. Strongest in the middle tones. |
| `grain_size` | `num` · 1 to 8 | `1` | Size of a grain in pixels. Does nothing without grain. |
| `grain_colour` | `bool` | `false` | Coloured grain instead of grey. |
| `exposure` | `num` · -3 to 3 | `0` | Light in stops: 1 doubles it. |
| `contrast` | `num` · -1 to 1 | `0` | Above 0 darker darks and lighter lights without clipping, below 0 flatter. |
| `saturation` | `num` · -1 to 1 | `0` | Above 0 stronger colours, -1 grey. |
| `warmth` | `num` · -1 to 1 | `0` | Above 0 towards orange, below 0 towards blue, at the same brightness. |

## Outputs

Primary file `finished.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `finished.png` | `image` | Yes |
| `finish.json` | `json` | No |

## Checks

| Check | Requirement |
| --- | --- |
| `alpha_kept` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 16 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Compare with the picture before at 100 %: bright rims along edges, lost shadows and lights, skin colour and grain that looks like dirt.

Use `./art describe finish --full` for integrity overrides.
