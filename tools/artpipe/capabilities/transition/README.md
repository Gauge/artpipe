# transition

Match action boundaries and bake a bridge sheet for ordered clip pairs.

Run `./art run workflows/artpipe/transition.json`. Each input is one registered straight-alpha action on an equal-cell, untrimmed atlas or animmeta sheet.
Each ordered pair of distinct clips gets a row with exit, intermediate frames and entry. Indices start at zero.
Match cost adds silhouette and ground-contact IoU losses to centroid velocity change in frame diagonals per second.
Set window above one to permit trimming. Blank candidates and scores above score_limit leave a gap for a missing pose.
Bridges dissolve premultiplied pixels. Dissimilar poses can ghost, and a warning names bridges where that shows. Timing and scores are in transitions.json.
Slip compares screen-ordered contact centers at the cut. Null means no comparable plants. An active slip gate requires measurements.
Repeated event tags count across the retained seam, including bridge time when event_ms is set.

## Example brief

```json
{"goal": "transition", "clips": ["$first", "$second"], "window": 3, "count": 2}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe transition --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `clips` | list of `atlas` or `animmeta` | Required | At least two registered clips. |
| `window` | `int` · at least 1 | `1` | Search this many frames from each end. |
| `count` | `int` · at least 0 | `1` | Intermediate frames per accepted bridge. |
| `method` | `str` · `"crossfade"`, `"flow"` | `"crossfade"` | Intermediate frames: alpha crossfade, or warp both poses along dense optical flow before blending to reduce double edges. |
| `duration_ms` | `int` · at least 1 | `null` | Intermediate frame hold, otherwise use exit duration. |
| `alpha` | `int` · 1 to 255 | `1` |  |
| `band` | `int` · at least 1 | `1` | Contact band height in pixels. |
| `event_ms` | `int` · at least 0 | `null` | Count identical tags within this span across a cut, otherwise compare boundary frames. |
| `score_limit` | `num` · at least 0 | `null` | Flag missing poses above this match cost. |
| `max_missing` | `int` · at least 0 | `null` |  |
| `max_slip_px` | `num` · at least 0 | `null` |  |
| `max_doubles` | `int` · at least 0 | `null` |  |

## Outputs

Primary file `transitions.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `transitions.json` | `transitions` | Yes |
| `bridges.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `ordered_pairs` | Structural |
| `missing` | <= `max_missing` |
| `slip_px` | <= `max_slip_px` |
| `doubles` | <= `max_doubles` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Inspect exit and entry choices, ghosting, inferred foot contacts and repeated cues.

Use `./art describe transition --full` for integrity overrides.

## Results

- 2/3 showcase examples marked `works` and 1 marked `limitation` on 2026-12-16 (`output/showcase/transition/showcase.json`).

## Known issues

- “The changing petals leave a double edge during the dissolve.” (`output/showcase/transition/showcase.json`, `budclosedcut`)
