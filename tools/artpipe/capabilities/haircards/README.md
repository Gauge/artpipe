# haircards

Cluster guide curves and build textured tapered ribbons with root weights.

Supply guides inline or as one JSON file in metres (+Y up). Average-linkage clustering uses equal arc-length samples. The reference normal orients each ribbon.
GLB uses straight alpha and _ROOT_WEIGHT from 1 to 0. Set color, and tip_color for a fade, to paint the strands. Without them the strips are white for tinting in your engine. JSON gives per-card weights, guide indices and top-left strip rectangles. Direction RGB encodes world root-to-tip unit vectors as (v+1)/2 in linear space.
Coverage shows projected geometry at each yaw. Red marks horizontal gaps within occupied scanline spans, amber marks multiple cards. Limits use the worst gap fraction of spans and excess layers per covered pixel.
With join=true, lay out one guide per card from one edge to the other. Neighboring edges meet halfway between guide samples. Only outer edges keep the requested width and taper. Separate unrelated clumps and inspect for twists and translucent seams.

## Example brief

```json
{"goal": "haircards", "cards": 2, "width": 0.18, "guides": [[[0, 0.6, 0], [0.02, 0.3, 0.1], [0.1, 0, 0.07]], [[0.03, 0.6, 0], [0.06, 0.1, 0.1]], [[0.15, 0.6, 0], [0.17, 0.3, 0.08], [0.12, 0.1, 0.14]]]}
```

## Options

See `./art describe haircards --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `json` | Optional | JSON array of root-to-tip guide polylines. |
| `guides` | `list` | `null` | Inline alternative to input, each curve an array of xyz points. |
| `cards` | `int` · at least 1 | `1` |  |
| `segments` | `int` · at least 1 | `8` |  |
| `width` | `num` · above 0 | `0.1` | Full root width in metres. |
| `taper` | `num` · > 0, ≤ 1 | `0.1` | Tip width as a fraction of root width. |
| `normal` | `list` | `[0, 0, 1]` | Reference surface normal. |
| `around` | `list` | `null` | Middle of the head [x,y,z]. Each strip then faces away from it, in place of normal. |
| `strip` | `list` | `[32, 128]` | Width and height of each texture in pixels. |
| `color` | `str` | `null` | Hair colour #rrggbb with slightly lighter and darker strands. White without it, ready for tinting. |
| `tip_color` | `str` | `null` | Colour #rrggbb the strands fade to at the tips. Needs color. |
| `angles` | `list` | `[-45, 0, 45]` | Review yaw from +Z toward +X. |
| `max_gap` | `num` · at least 0 | `null` |  |
| `max_overdraw` | `num` · at least 0 | `null` |  |
| `join` | `bool` | `false` | Give adjacent cards shared edge positions. Supply one guide per card in order across a continuous strip. |

## Outputs

Primary file `cards.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `cards.glb` | `glb` | Yes |
| `cards.json` | `json` | Yes |
| `strips.png` | `image` | Yes |
| `direction.png` | `image` | Yes |
| `coverage.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `ribbons` | Structural |
| `gap` | <= `max_gap` |
| `overdraw` | <= `max_overdraw` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `trimesh`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect tips and root alignment, then compare the geometric gap proxy with visible alpha holes.

Use `./art describe haircards --full` for integrity overrides.

## Known issues

- Gaps between ribbons can remain visible without an underlying scalp mesh, especially across fringes.
