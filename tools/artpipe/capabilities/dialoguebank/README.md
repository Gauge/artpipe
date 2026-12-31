# dialoguebank

Render speaker, locale and direction-bound dialogue banks with acoustic and placeholder QA.

Bind speaker profiles, locales and optional direction notes to line IDs via inline options or a script JSON file. Each line renders through the existing `voice` step (Kokoro CPU for neutral English; Qwen for directed or multilingual takes) into `lines/<locale>/<id>.wav`, indexed by `bank.json` and `cues.json`. Speakers without a voice get one each. For Kokoro set voice and speed per speaker. For Qwen use qwen_voice and describe pace in instruction. The plan and `bank.json` name it. Placeholder syntax, cross-locale parity, cold starts, clipped endings and cue timing are always measured and optionally gated via explicit thresholds. Provide either a script or inline lines, not both; the lines list must be nonempty (inline or in the script), and each line requires id and nonempty text. For Kokoro, the planner additionally requires the onnxruntime package and espeak-ng command.

## Example brief

```json
{"goal": "dialoguebank", "speakers": {"guide": {}}, "lines": [{"id": "ready_01", "speaker": "guide", "locale": "en-US", "text": "The recording is ready."}]}
```

## Options

See `./art describe dialoguebank --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `script` | `dialogue_script` or `json` | Optional | JSON file with speakers and lines. Mutually exclusive with inline lines. |
| `speakers` | `object` | `null` | Map of speaker IDs to voice, engine, speed, instruction and locale overrides. |
| `lines` | `list` | `null` | Line objects require id and nonempty text; speaker, locale, direction and placeholders are optional. |
| `locale` | `str` | `null` | Locale tag for lines and speakers without one. Unset: the script's locale, else en-US. |
| `engine` | `str` · `"kokoro"`, `"qwen"` | `null` | Default voice engine when speaker and line omit engine. |
| `device` | `str` · `"auto"`, `"cpu"`, `"cuda"` | `null` | Compute device for Qwen lines. |
| `placeholder_values` | `object` | `null` | Default placeholder substitution map for synthesis. |
| `subtitle_format` | `str` · `"vtt"`, `"srt"` | `null` | Optional per-line subtitle format written beside each WAV. |
| `silence_threshold_dbfs` | `num` · -90 to -5 | `-45.0` | RMS threshold in dBFS used to detect speech onset and ending tail. |
| `max_placeholder_errors` | `int` · at least 0 | `null` | Fail if malformed, unresolved or cross-locale placeholder errors exceed this count. |
| `max_cold_start_ms` | `num` · at least 0 | `null` | Fail if any line leading silence exceeds this duration in ms. |
| `max_clipped_endings` | `int` · at least 0 | `null` | Fail if lines with clipped endings exceed this count. |
| `max_cue_drift_ms` | `num` · at least 0 | `null` | Fail if cue-to-WAV duration drift exceeds this limit in ms. |

## Outputs

Primary file `bank.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `bank.json` | `dialoguebank` | Yes |
| `cues.json` | `cues` | Yes |
| `lines` | `directory` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `valid_cues` | Structural |
| `placeholder_errors` | <= `max_placeholder_errors` |
| `cold_start_ms` | <= `max_cold_start_ms` |
| `clipped_endings` | <= `max_clipped_endings` |
| `cue_drift_ms` | <= `max_cue_drift_ms` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy` |
| Commands | `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 8 | 3 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models voice, qwen-voice

## Review

Audition rendered lines at 1x speed and inspect bank.json for placeholder, cold-start, tail and cue flags.

Use `./art describe dialoguebank --full` for integrity overrides.
