# billboardfx

Bake six directional transmission maps, optical flow and soft depth for a particle atlas.

Run `./art run workflows/artpipe/billboardfx.json` or supply an untrimmed, single-page straight-alpha atlas and its PNG.
Blender treats alpha as optical density through a uniform slab of thickness_px, an approximation for translucent FX.
RGB stores linear response to ±X (right), ±Y (up), ±Z (viewer). Select by sign and blend by squared unit light components.
Flow RG encodes next-frame displacement in pixels (right/down). The last one-shot frame holds still.
Use linear camera depths in metres with the fade formula in billboard.json. Depth is the median scattering position, with 1 nearest the viewer.

## Example brief

```json
{"goal": "billboardfx", "input": "$atlas", "sheet": "$sheet"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe billboardfx --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `atlas` | Required |  |
| `sheet` | `image` | Required |  |
| `thickness_px` | `num` · at least 0.001 | `12` |  |
| `flow_px` | `num` · at least 0.001 | `16` |  |
| `fade_m` | `num` · at least 1e-06 | `0.1` |  |
| `billboard` | `str` · `"vertical"`, `"full"`, `"fixed"` | `"full"` |  |

## Outputs

Primary file `billboard.json` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `billboard.json` | `billboardfx` | Yes |
| `atlas.png` | `image` | Yes |
| `atlas.json` | `atlas` | Yes |
| `flipbook.json` | `flipbook` | Yes |
| `positive.png` | `image` | Yes |
| `negative.png` | `image` | Yes |
| `flow.png` | `image` | Yes |
| `depth.png` | `image` | Yes |
| `25d.json` | `asset25d` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Check light reversal, flow at births and loop wrap, and intersection softness.

Use `./art describe billboardfx --full` for integrity overrides.

## Results

- 3/3 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/billboardfx/showcase.json`).
