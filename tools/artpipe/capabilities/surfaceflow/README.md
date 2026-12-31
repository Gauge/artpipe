# surfaceflow

Bake a periodic flow map, foam mask and two-phase surface loop.

Run `./art run workflows/artpipe/surfaceflow.json`. Supply a repeating texture (or use `tile`) and arrows or an aligned RGBA brush layer.
Decode linear velocity bytes as (RG − 128) × range_px / 127 using `flow.json`. Foam is normalized velocity change. Halfway through a cycle two copies of the texture overlap: contrast drops by about a tenth and single strokes show twice, so prefer even textures and short arrows. Obstacles taper nearby displacement to keep both sampling phases outside the mask.
The report compares the last and first texels on both axes, checks the exact cycle boundary and counts leaks. Use `@asset/atlas.json` with `flipbook`.

## Example brief

```json
{"goal": "surfaceflow", "input": "$tile", "arrows": [[0, 0, 12, 4]]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe surfaceflow --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Tiling source texture. |
| `paint` | `image` | Optional | Sparse RG direction strokes with alpha as confidence. Use the velocity encoding below. |
| `obstacles` | `image` | Optional | Aligned grayscale mask. White (128+) stays fixed. |
| `arrows` | `list` | `[]` | Brush marks [int x, int y, dx, dy] (x, y >= 0 inside texture; pixels per loop, right and down positive). Supply arrows or paint. |
| `range_px` | `num` · above 0 | `32` | Strictly positive (> 0) signed range for painted input. Output range expands to avoid clipping. |
| `sigma` | `num` · above 0 | `null` | Strictly positive (> 0) interpolation radius in pixels, defaults to 1/6 of the longer side. |
| `count` | `int` · at least 3 | `24` |  |
| `fps` | `num` · > 0, ≤ 1000 | `24` | Strictly positive (> 0) playback frame rate up to 1000. |
| `max_border` | `num` · at least 0 | `null` | Maximum opposing border mean absolute difference in byte levels across frames and maps. |

## Outputs

Primary file `atlas.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `atlas.png` | `image` | Yes |
| `atlas.json` | `atlas` | Yes |
| `preview.webp` | `image` | No |
| `frames` | `directory` | No |
| `velocity.png` | `image` | Yes |
| `foam.png` | `image` | Yes |
| `flow.json` | `flow` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `no_leaks` | Structural |
| `periodic` | Structural |
| `border` | <= `max_border` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect the tiled loop at speed for stretch, edge jumps, obstacle leaks and pulsing.

Use `./art describe surfaceflow --full` for integrity overrides.

## Results

- 3/3 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/surfaceflow/showcase.json`).
