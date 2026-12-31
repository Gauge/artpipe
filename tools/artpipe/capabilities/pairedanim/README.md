# pairedanim

Synchronize two actors or a prop and align their contact points.

Run `./art run workflows/artpipe/pairedanim.json`. Use straight-alpha single-sheet atlas or animmeta clips with untrimmed equal cells per actor.
Specify ordered zero-based source frame pairs. A point is a visible socket name or a normalized top-left [x,y].
Repeat one frame index to hold that actor. Each interval stretches to the longer duration, preserving all frame starts.
The solver averages simultaneous point offsets and linearly interpolates B's root relative to A between keys.
Roots are pivot positions in output pixels (+Y down), with top-left as fallback. The bake rounds translations to integer pixels.
Read matching rectangles and durations from pair.json for a.png and b.png. preview.png draws B over A.
Contact gaps measure each point pair after rounding. Penetration is 2D alpha overlap area and includes intentional occlusion.

## Example brief

```json
{"goal": "pairedanim", "a": "$first", "b": "$second", "contacts": [{"a": 2, "b": 1, "points": [["hand", "grip"]]}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe pairedanim --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `a` | `atlas` or `animmeta` | Required |  |
| `b` | `atlas` or `animmeta` | Required |  |
| `contacts` | `list` | Required | Nonempty ordered {a,b,points} frame pairs with nondecreasing nonnegative integer indices and no repeated (a,b) pair. Each points list holds one or more pairs of normalized [x,y] positions in [0,1] or socket names. |
| `alpha` | `int` · 1 to 255 | `1` | Minimum alpha included in overlap. |
| `max_gap_px` | `num` · at least 0 | `null` | Largest contact separation after pixel alignment. |
| `max_overlap_px` | `int` · at least 0 | `null` | Largest overlap area in pixels across all keys. |

## Outputs

Primary file `pair.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `pair.json` | `pairedanim` | Yes |
| `a.png` | `image` | Yes |
| `b.png` | `image` | Yes |
| `preview.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `synchronized` | Structural |
| `gap_px` | <= `max_gap_px` |
| `overlap_px` | <= `max_overlap_px` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect grip spacing at contacts and unintended overlap in preview.png.

Use `./art describe pairedanim --full` for integrity overrides.

## Results

- 3/3 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/pairedanim/showcase.json`).
