# pixelanim

Lock directional sprite clips to one texel grid, palette and edge treatment.

Run `./art run workflows/artpipe/pixelanim.json`. Supply dirsprite color, atlas.json and dirsprite.json from one orthographic bake.
Set the longest side in texels with `size`. Use a hex RGB palette or fit `colors` (default 16) across every pose.
Optional hex `outline` adds one outer texel. Add a normal pass and `facet_angle` in degrees to ink normal breaks with the same color.
`pan` lists horizontal camera offsets in texels. Compare snapped and bilinear sampling after compensating whole pixels in motion.json.
`max_shimmer` gates the peak fraction of visible texels that flash A-B-A on adjacent orbit views. Genuine detail can also flash.
Read pivot, mirrored directions, timing and events from 25d.json. The preview cycles stored poses at source timing.
Use `"indexed":{"transparent":0,"reserved":{"7":"#FFA020"}}` for editable cels and tagged frame ranges. See [indexed cels](../../../../docs/artpipe/kinds/pixelize.md#indexed-cels).

## Example brief

```json
{"goal": "pixelanim", "input": "$sheet", "atlas": "$atlas", "views": "$views", "size": 32}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe pixelanim --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required |  |
| `atlas` | `atlas` | Required |  |
| `views` | `dirsprite` | Required |  |
| `normal` | `image` | Optional |  |
| `size` | `int` · 1 to 2048 | `64` |  |
| `colors` | `int` · 1 to 256 | `null` |  |
| `palette` | `list` | `null` |  |
| `outline` | `str` | `null` |  |
| `facet_angle` | `num` · 0 to 180 | `null` |  |
| `alpha_threshold` | `int` · 1 to 255 | `128` |  |
| `pan` | `list` | `[0, 0.25, 0.5, 0.75, 1]` |  |
| `max_shimmer` | `num` · 0 to 1 | `null` |  |
| `indexed` | `object` | `null` | Export cels/*.png and timeline.json with shared indexed slots. Set transparent and reserved. |

## Outputs

Primary file `pixels.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `pixels.png` | `image` | Yes |
| `25d.json` | `asset25d` | Yes |
| `motion.json` | `pixelmotion` | Yes |
| `preview.webp` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `shimmer` | <= `max_shimmer` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 512 | 8 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check creases, feet, silhouette clipping and flashes at native resolution.

Use `./art describe pixelanim --full` for integrity overrides.

## Known issues

- One-pixel features such as thin antennas and specular highlights can flicker across views even with a locked palette.
