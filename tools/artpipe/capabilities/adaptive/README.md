# adaptive

Align stems to a common bar grid and render stereo stingers.

Set the bar count, tempo and meter. Optional offsets are signed frames at 48 kHz. Stems are trimmed or padded to the same length. preview.wav averages the aligned stems by default. Stingers retain their full tails. See layers.json for offsets and lengths.

## Example brief

```json
{"goal": "adaptive", "stems": ["$base", "$layer"], "stingers": ["$accent"], "bpm": 120, "bars": 3}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe adaptive --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `stems` | list of `audio` | Required |  |
| `stingers` | list of `audio` | Optional |  |
| `sustain_bars` | `list` | `null` | Zero-based interior [first,end) bars to split intro, sustain and release on all tracks. |
| `bpm` | `num` · 4 to 1000 | Required |  |
| `meter` | `list` | `[4, 4]` |  |
| `bars` | `int` · at least 1 | Required |  |
| `offsets` | `list` | `null` | Signed 48 kHz frame delays per stem. |
| `pad_mode` | `str` · `"silence"`, `"loop"` | `"silence"` | Pad short stems with silence or loop them to fill the bar grid. |
| `target_rms_db` | `num` · -60 to -3 | `null` | Optional per-stem target RMS level in dBFS, peak-limited to -1 dBFS. |
| `stem_gain` | `num` · 0.01 to 1 | `null` | Optional fixed linear gain per stem in preview.wav (default 1/len(stems)) so layered states keep identical shared-stem level. |

## Outputs

Primary file `preview.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `preview.wav` | `audio` | Yes |
| `layers.json` | `json` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `aligned` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy` |
| Commands | `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 110 | 5 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check downbeats, stem alignment and one-shot tails.

Use `./art describe adaptive --full` for integrity overrides.

## Known issues

- Dry stems levelled to the same RMS can gate off between notes without natural pad, intro build or release tail; audition transitions and mixes.
