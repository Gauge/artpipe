# sockettrack

Track marked attachment points in both directions with optical flow.

Run `./art run workflows/artpipe/sockettrack.json`. Supply one straight-alpha, untrimmed atlas or animmeta sheet with equal cells per clip.
Use zero-based frames, normalized top-left x/y and clockwise degrees. Mark each socket once or add corrections.
Existing non-null samples are keys. New marks must use empty slots. Each gap tracks forward, with reverse tracking before the first key.
Every step checks reverse flow and estimates rotation from neighboring points. Set fb_px to reject inconsistent flow.
On loss the last pose stays hidden until another key. Repeat patterns and symmetric patches can mislead flow.
Source companion links are retained as source_companions because derived files would be stale. Use animmeta for repacking.

## Example brief

```json
{"goal": "sockettrack", "input": "$atlas", "anchors": {"center": [{"frame": 0, "x": 0.5, "y": 0.5}]}, "fb_px": 1}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe sockettrack --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `atlas` or `animmeta` | Required |  |
| `anchors` | `object` | Required | Nonempty map of socket names to nonempty lists of {frame,x,y,angle?} marks (unique nonnegative integer frames; x, y in [0, 1)). |
| `window` | `int` · at least 3 | `15` | Lucas-Kanade patch width in pixels. |
| `fb_px` | `num` · at least 0 | `null` | Hide a point if its round trip exceeds this many pixels. |
| `max_lost` | `int` · at least 0 | `null` | Fail above this many lost socket samples. |

## Outputs

Primary file `animmeta.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `animmeta.json` | `animmeta` | Yes |
| `sheet.png` | `image` | Yes |
| `tracking.json` | `tracking` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `complete` | Structural |
| `lost` | <= `max_lost` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Check tracking.json failures and inspect motion near occlusions or repeated textures.

Use `./art describe sockettrack --full` for integrity overrides.

## Results

- 3/3 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/sockettrack/showcase.json`).
