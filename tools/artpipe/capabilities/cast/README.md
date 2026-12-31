# cast

Render a recurring synthetic speaker and compare lines to the approved anchor.

Use an approved synthetic PCM anchor (e.g. `@sample` from `voice`), its transcript, language and stable speaker ID. Supply lines with unique `id`, `text` and optional `language` from Qwen voice. Keep anchor and seed fixed to recur. See `workflows/artpipe/cast.json`.

Install with `./art setup --tools cast`, then `./art install cast` (4.1 GB). CPU by default. `device=cuda` locks the GPU for TTS.

`cast.json` compares speaker embedding cosine, pitch, level, pace and eSpeak phonemes of intended vs Whisper-recognized text. Japanese uses character distance. This is an intelligibility proxy, sensitive to ASR and language. Optional gates apply to the worst generated line.

## Example brief

```json
{"goal": "cast", "speaker": "attendant", "anchor": "$audio", "transcript": "The ferry leaves at noon. Please have your ticket ready when you board.", "lines": [{"id": "arrival", "text": "The next ferry arrives at noon.", "language": "English"}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe cast --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `anchor` | `audio` | Required |  |
| `speaker` | `str` | Required |  |
| `transcript` | `str` | Required |  |
| `language` | `str` | `"English"` |  |
| `lines` | `list` | Required |  |
| `device` | `str` · `"cpu"`, `"cuda"` | `"cpu"` |  |
| `min_similarity` | `num` · -1 to 1 | `null` |  |
| `max_phone_error` | `num` · at least 0 | `null` |  |

## Outputs

Primary file `cast.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `cast.json` | `cast` | Yes |
| `lines` | `directory` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `similarity` | >= `min_similarity` |
| `phone_error` | <= `max_phone_error` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy` |
| Commands | `espeak-ng`, `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 8192 | 3 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Audition each WAV against the anchor at normal speed. Check names, phrasing, delivery and locale.

Use `./art describe cast --full` for integrity overrides.
