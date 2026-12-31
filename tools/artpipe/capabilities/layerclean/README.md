# layerclean

Clean layer edges: solve edge colours against the layers below, move specks, bleed colour, restore exact pixels.

See docs/artpipe/LAYERS.md for the staged workflow. Runs the cleanup passes of layer_cleanup, then corrects every pixel that does not recomposite to the picture (beyond 1 level), first on the visible normal layer that shows most there. Where no 8-bit colour works, every normal layer that still shows enough takes the picture's colour, divided by the Multiply layers above. Hard-cut pixels on a layer's outer edge that mix with an opaque layer below then get partial opacity (plate_edges in cleanup.json counts them; a layer it would barely help keeps its edges and is listed under plate_edges.skipped); run layerfill first, because the colour below must be filled in. Some pale or dark edge lines can remain, mostly where two cutouts meet or the fill is wrong: check each layer on a contrasting plate.

## Example brief

```json
{"goal": "layerclean", "layerset": "$layerset", "input": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe layerclean --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `layerset` | `layerset` | Required | layerset.json to clean. |
| `input` | `image` | Required | The picture the layers must recomposite to. |
| `pixel_art` | `bool` | `null` | Leave out: the picture itself says whether it is pixel art and how large a cell is. true or false wins over that. In pixel art every cell of a layer is one colour, and is there or is not. |
| `unmix` | `bool` | `true` | Solve soft edge colours, and the opacity of hard-cut edges over filled layers, so less background stays on a layer. |
| `specks` | `bool` | `true` | Move small islands under min_island pixels to a surrounding layer when one exists; the largest island and islands with no surrounding layer stay. |
| `fringe` | `bool` | `false` | Drop faint unexplained edge pixels. |
| `min_island` | `int` · 1 to 4096 | `16` | Speck size limit in pixels. |
| `bleed` | `int` · 0 to 16 | `2` | Pixels of colour bled under transparent edges. |

## Outputs

Primary file `layerset.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `layerset.json` | `layerset` | Yes |
| `layers` | `directory` | Yes |
| `masks` | `directory` | Yes |
| `composite.png` | `image` | Yes |
| `cleanup.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 4096 | 32 | 10 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Place each layer on black and on white: no halo, no specks.

Use `./art describe layerclean --full` for integrity overrides.
