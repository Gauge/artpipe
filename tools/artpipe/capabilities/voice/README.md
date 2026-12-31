# voice

Render dialogue and timing cues.

Kokoro uses English sentence cues. Qwen supports direction and multilingual speech with a single cue. Use the speakers returned by `./art route voice --full`. Timing, pronunciation and engine choice: docs/artpipe/kinds/speech.md.

## Example brief

```json
{"goal": "voice", "text": "The recording is ready."}
```

## Options

See `./art describe voice --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `reference` | `audio` | Optional | Reference WAV supplying the total duration. |
| `fit` | `object` | `null` | seconds or reference duration, min_seconds, max_seconds, leading_ms, trailing_ms, anchors [{word,at,source?}] in seconds. |
| `pronunciations` | `object` | `null` | Written terms mapped to spoken spellings, preserving the original caption. |
| `engine` | `str` · `"kokoro"`, `"qwen"` | `"kokoro"` |  |
| `text` | `str` | Required |  |
| `voice` | `str` | `null` | Kokoro defaults to af_heart and Qwen to Ryan. |
| `language` | `str` | `"English"` |  |
| `speed` | `num` · 0.5 to 2 | `null` | Kokoro only. Defaults to 1. |
| `instruction` | `str` | `null` | Qwen delivery direction. |
| `device` | `str` · `"auto"`, `"cpu"`, `"cuda"` | `null` | Kokoro uses CPU. Qwen defaults to auto. |

## Outputs

Primary file `voice.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `voice.wav` | `audio` | Yes |
| `audio.json` | `audioinfo` | Yes |
| `cues.json` | `cues` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy` |
| Commands | `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 2 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models voice, qwen-voice

## Review

Audition pronunciation, cues and headroom.

Use `./art describe voice --full` for integrity overrides.
