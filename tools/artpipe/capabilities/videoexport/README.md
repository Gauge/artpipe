# videoexport

Encode video or PNG sequences with optional WAV soundtrack and subtitles to MP4/WebM and verify A/V sync.

Package `frames.json` sequences (`@guidedvideo`, `@interpolate`, `@videocut/frames.json`), PNG directories or MP4/WebM clips into `video.mp4` using H.264 video when available (MPEG-4 Part 2 fallback) and AAC audio when audio is present (and optional VP9/Opus `video.webm` when `webm` is true), muxing optional WAV soundtracks (`@mixpreview`, `@voice`, `@music`, `@videofoley`, `@audiopack`) and soft subtitles (`@subtitles` VTT/SRT).
`align` reconciles mismatched picture and audio lengths (`pad_audio` pads/trims audio to picture duration, `trim` cuts to the shorter stream, `hold_frame` holds the final video frame until audio finishes, `loop_audio` tiles audio with a 10 ms seam fade across picture duration). `audio_offset_ms` shifts audio start relative to frame 0, and `target_lufs` applies EBU R128 loudness normalization.
Every delivered container is probed with `ffprobe`, and audio is analyzed for EBU R128 loudness; `videoexport.json` records stream codecs, dimensions, frame rate, loudness, start-PTS drift and A/V duration drift (`av_drift_ms`). Limits: YUV420p MP4/WebM composites RGBA frames over solid black (no transparent WebM alpha), TTML subtitles are rejected (use VTT or SRT), and AAC/Opus packet framing introduces up to ~25–45 ms container tail rounding.

## Example brief

```json
{"goal": "videoexport", "input": "$frames", "audio": "$mix", "webm": true}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe videoexport --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `video` or `sequence` or `directory` | Required | Source MP4/WebM clip, frames.json sequence (@guidedvideo, @interpolate) or PNG frame directory. |
| `audio` | `audio` | Optional | Optional WAV soundtrack (@mixpreview, @voice, @music, @videofoley, @audiopack) to mux. |
| `subtitles` | `subtitles` | Optional | Optional VTT or SRT caption track (@subtitles) to mux as soft subtitles. |
| `webm` | `bool` | `false` | Also deliver VP9 + Opus video.webm alongside video.mp4. |
| `fps` | `num` · 1 to 240 | `null` | Frame rate override; defaults to source video or frames.json fps (24 for raw PNG folders). |
| `width` | `int` · 16 to 8192 | `null` | Must be an even integer for YUV420p encoding. |
| `height` | `int` · 16 to 8192 | `null` | Must be an even integer for YUV420p encoding. |
| `align` | `str` · `"pad_audio"`, `"trim"`, `"hold_frame"`, `"loop_audio"` | `"pad_audio"` | Reconcile picture and audio durations: pad_audio, trim, hold_frame or loop_audio. |
| `audio_offset_ms` | `num` · -60000 to 60000 | `0` | Audio start offset relative to frame 0 in milliseconds. |
| `target_lufs` | `num` · -70 to -5 | `null` | Optional EBU R128 integrated loudness target in LUFS for muxed audio. |
| `keep_source_audio` | `bool` | `true` | Retain embedded audio from a video input when audio is omitted. |
| `max_av_drift_ms` | `num` · 0 to 5000 | `null` | Optional maximum allowed decoded A/V duration drift in milliseconds. |

## Outputs

Primary file `video.mp4` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `video.mp4` | `video` | Yes |
| `videoexport.json` | `json` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `av_sync` | Structural |
| `av_drift_ms` | <= `max_av_drift_ms` |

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

Watch and listen to video.mp4 (and video.webm) from start to end; confirm audio hits, speech sync, loudness and subtitle timing.

Use `./art describe videoexport --full` for integrity overrides.
