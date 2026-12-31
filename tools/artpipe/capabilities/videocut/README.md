# videocut

Trim, join, crossfade, speed-change or reverse video clips and PNG frame sequences.

Trim a single clip or join several MP4/WebM clips, `frames.json` sequences (`@guidedvideo`, `@interpolate`) and PNG frame directories into one coherent timeline.
Omit `cuts` to apply `start`, `end`, `speed` and `reverse` across every entry in `clips` in order. Supply `cuts` as `[{clip, start, end, speed, reverse}]` (zero-based `clip` index into `clips`) for multi-cut edits and re-ordering.
Input of another size is fitted onto the output canvas: shapes within 5% fill it and lose a little at two sides, others get black bars (even dimensions for YUV420p compatibility). `crossfade_s` blends overlapping tail/head frames and cosine-crossfades embedded audio.
Writes `video.mp4`, lossless `frames/` PNGs, `frames.json` (`artpipe.frames.v1`) and `videocut.json` (plus `audio.wav` when embedded audio is present and `keep_audio` is true). Limits: speed changes resample discrete frames without optical-flow synthesis (chain `interpolate` for slow-motion smoothness), and YUV420p MP4 has no alpha: transparent frames stand on `background` there, while `frames/` retains RGBA.

## Example brief

```json
{"goal": "videocut", "clips": ["$clip_a", "$clip_b"], "crossfade_s": 0.25}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe videocut --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `clips` | list of `video` or `sequence` or `directory` | Required | Nonempty ordered MP4/WebM clips, frames.json sequences or PNG frame directories. |
| `cuts` | `list` | `null` | Optional nonempty ordered [{clip?, start?, end?, speed?, reverse?}] segments in seconds. |
| `start` | `num` · at least 0 | `0` | Start time in seconds when cuts is omitted. |
| `end` | `num` · at least 0 | `null` | End time in seconds when cuts is omitted; must be greater than start when set. |
| `speed` | `num` · 0.1 to 10.0 | `1.0` | Playback speed multiplier (>1 faster, <1 slower). |
| `reverse` | `bool` | `false` |  |
| `crossfade_s` | `num` · 0 to 10.0 | `0.0` | Dissolve duration in seconds between consecutive joined segments. |
| `fps` | `num` · 1 to 240 | `null` | Output frame rate; defaults to first clip fps (or 24 for raw PNG directories). |
| `width` | `int` · 16 to 8192 | `null` | Must be an even integer for YUV420p encoding. |
| `height` | `int` · 16 to 8192 | `null` | Must be an even integer for YUV420p encoding. |
| `keep_audio` | `bool` | `true` | Preserve, trim, speed-adjust and crossfade embedded clip audio when present. |
| `loop` | `bool` | `false` |  |
| `background` | `str` | `"#000000"` | #rrggbb behind transparent frames in video.mp4. The PNG frames stay transparent. |

## Outputs

Primary file `video.mp4` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `video.mp4` | `video` | Yes |
| `frames.json` | `sequence` | Yes |
| `frames` | `directory` | Yes |
| `videocut.json` | `json` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `nonempty_clip` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |
| Commands | `ffmpeg`, `ffprobe` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 512 | 16 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Watch video.mp4 at target fps across every cut and dissolve; check frame pacing, aspect framing and audio continuity.

Use `./art describe videocut --full` for integrity overrides.
