# transcriptalign

Align spoken audio to word or character timings and flag transcript mismatches.

Align speech to words or characters and flag substitutions, missing tokens and extra words. The default Whisper engine requires AudioQA's faster-whisper and CTranslate2 under `packages/audioqa/` and the multilingual MIT weights under `models/audioqa/faster-whisper-large-v3-turbo/`. Run `./art doctor --plan transcriptalign` to check these local dependencies. Choose `energy` for timing estimates without AudioQA. It cannot verify words. The error, mismatch and matched ratio limits require `whisper`. Both engines emit `alignment.json` and `subtitles`-compatible `cues.json`; supplying `fit` or `reference` also writes `fitted.wav` (needs `ffmpeg`).

## Example brief

```json
{"goal": "transcriptalign", "input": "$audio", "text": "The recording is ready."}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe transcriptalign --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `reference` | `audio` | Optional | Reference WAV supplying the total duration (cannot be combined with fit.seconds; requires ffmpeg and writes fitted.wav). |
| `input` | `audio` | Required | 16-bit PCM WAV speech take or @voice step. |
| `cues` | `cues` | Optional | Optional cues.json supplying reference text when text option is omitted. |
| `fit` | `object` | `null` | Duration/anchor fit (requires ffmpeg, writes fitted.wav, tempo 0.5..2): seconds (positive, not with reference), min_seconds <= max_seconds (>0), leading_ms/trailing_ms (>=0), anchors [{word,at,source?}] with increasing zero-based word indices and nonnegative seconds. |
| `text` | `str` | `null` | Reference transcript to align. Required unless cues input is provided. |
| `language` | `str` | `null` | BCP-47 locale, ISO-639-1 code or language name. Null auto-detects. |
| `unit` | `str` · `"auto"`, `"word"`, `"char"` | `"auto"` | Alignment granularity; auto selects char for CJK/no-space scripts and word otherwise. |
| `engine` | `str` · `"whisper"`, `"energy"` | `"whisper"` | whisper uses local faster-whisper-large-v3-turbo (MIT); energy uses CPU speech-activity estimation. |
| `device` | `str` · `"cpu"`, `"auto"`, `"cuda"` | `"cpu"` | Compute device for whisper. Defaults to cpu (int8) to avoid GPU render-lock contention. |
| `max_words_per_cue` | `int` · 1 to 64 | `8` | Maximum aligned tokens grouped per cue in cues.json. |
| `max_error_rate` | `num` · 0 to 10 | `null` | Fail if word or character error rate exceeds this value (requires engine=whisper). |
| `max_mismatches` | `int` · at least 0 | `null` | Fail if total substituted, missing and extra tokens exceed this count (requires engine=whisper). |
| `min_matched_ratio` | `num` · 0 to 1 | `null` | Fail if matched reference token ratio falls below this value (requires engine=whisper). |

## Outputs

Primary file `alignment.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `alignment.json` | `alignment` | Yes |
| `cues.json` | `cues` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `monotonic_timings` | Structural |
| `error_rate` | <= `max_error_rate` |
| `mismatches` | <= `max_mismatches` |
| `matched_ratio` | >= `min_matched_ratio` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2048 | 2 | 4 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Audition audio against cues.json and inspect alignment.json mismatches for dropped, swapped or extra tokens.

Use `./art describe transcriptalign --full` for integrity overrides.

## Known issues

- Without word recognition, rough activity-based alignment can start a cue inside a leading pause.
