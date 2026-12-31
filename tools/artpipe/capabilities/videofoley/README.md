# videofoley

Spot region contacts against a clean first frame and place approved WAVs.

Use constant-rate MP4/WebM and trimmed PCM16 samples. Regions follow first-frame coordinates under translation. Disable motion for blank backgrounds.
A rising change across the threshold cues one sample. Cuts, occlusion and changing lighting can trigger false contacts. When no contacts meet threshold (or placed samples are silent), the step succeeds with a silent `foley.wav` and emits a caller warning in `warnings` and `cues.json`.
Declare zero-based sample indices in clips.
Edit the placements in cues.json for mixpreview with the same ordered effects inputs. Preview ends with video, attenuating only to avoid clipping.
Plan with `./art plan workflows/artpipe/videofoley.json --inputs '{"video":"input/clip.mp4","tap":"input/tap.wav"}'`.

## Example brief

```json
{"goal": "videofoley", "video": "$video", "samples": ["$tap"], "zones": [{"rect": [0.42, 0.75, 0.16, 0.12], "clips": [0]}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe videofoley --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `video` | `video` | Required |  |
| `samples` | list of `audio` | Required |  |
| `zones` | `list` | Required | Nonempty list of {rect, clips}. Each rect is [x,y,w,h] in [0,1] (w,h > 0 inside frame) and clips is a nonempty list of zero-based sample indices. |
| `motion` | `bool` | `true` |  |
| `threshold` | `num` · 0 to 1 | `0.06` | Mean absolute luma change as a fraction of full scale. |
| `cooldown_ms` | `num` · at least 0 | `0` |  |
| `relative` | `bool` | `true` | Subtract the mean change outside every zone, and ignore frames where that change alone passes threshold, so cuts, flicker and whole-frame noise are not contacts. |

## Outputs

Primary file `foley.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `foley.wav` | `audio` | Yes |
| `cues.json` | `foleycues` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `cv2`, `scipy`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Compare first contact frames, extra hits, leading silence and truncated tails.

Use `./art describe videofoley --full` for integrity overrides.

## Known issues

- Contact detection can miss a step or place a cue a frame early when motion enters a region border; review placements in cues.json.
