# voicefill

Replace a word or sentence in a voice recording in its own voice while keeping all surrounding audio bit-exact.

Only voices whose owner agreed may be cloned: obtain and record explicit speaker consent before running `voicefill` on any human recording.
`voicefill` locates `find` (a word, phrase or sentence) in `input` using `transcriptalign` (either from a supplied `@align` `alignment.json` or by running `transcriptalign` with faster-whisper word timestamps automatically), snaps coarse Whisper word boundaries into the local 10 ms acoustic stop-closure or inter-word energy valley so adjacent syllables do not bleed, synthesizes `replace` in the speaker's own voice from the recording itself via installed `Qwen3-TTS 0.6B Base` (`models/voice/base`, Apache-2.0), trims TTS leading/trailing silence, matches active RMS loudness and stereo pan balance to the replaced span, and joins both ends with short raised-cosine fades (`fade_ms`) strictly inside the span.
Every PCM byte before the replaced span and every PCM byte after the replaced span is copied raw without float round-trip, keeping all audio outside the span bit-exact (`outside_unchanged: true`).
Limits: background music or heavy room reverb under the recording is not regenerated behind the new words (repair dry dialogue stems before mixing), prosody/intonation jumps can be audible on very short single-syllable punch-ins inside fast emotional speech, and heavily slurred coarticulated words without an acoustic dip can still blend ~20 ms across a boundary.

## Example brief

```json
{"goal": "voicefill", "input": "$recording", "find": "channel three", "replace": "channel seven"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe voicefill --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `audio` | Required | PCM16, PCM24 or PCM32 mono or stereo WAV voice recording whose speaker consented to voice cloning. |
| `alignment` | `json` | Optional | Optional alignment.json from @transcriptalign; when omitted, transcriptalign runs automatically on input. |
| `find` | `str` | Required | Nonempty word, phrase or sentence in the recording to replace (located via transcriptalign). |
| `replace` | `str` | Required | Nonempty word, phrase or sentence to synthesize in the recording's voice. |
| `transcript` | `str` | `null` | Optional nonempty full reference transcript of input; auto-transcribed with faster-whisper when omitted. |
| `occurrence` | `int` · 1 to 1000 | `1` | 1-based match index when find appears multiple times in the recording. |
| `language` | `str` | `"English"` | Spoken language (English, Japanese, Korean, Chinese, Spanish, French, German, Italian, Portuguese, Russian). |
| `device` | `str` · `"cuda"`, `"cpu"` | `"cuda"` | Execution device for Qwen3-TTS Base voice synthesis (cuda or cpu). |
| `fade_ms` | `num` · 1.0 to 100.0 | `15.0` | Raised-cosine crossfade duration in milliseconds inside both boundaries of the replaced span. |
| `pad_ms` | `num` · 0.0 to 150.0 | `15.0` | Maximum boundary cushion in milliseconds around aligned target words, clamped inside adjacent words. |
| `trim_db` | `num` · -70.0 to -18.0 | `-42.0` | Silence trim threshold in dB below synthesized peak to strip TTS leading and trailing dead air. |

## Outputs

Primary file `voice.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `voice.wav` | `audio` | Yes |
| `voicefill.json` | `audioinfo` | Yes |
| `replacement.wav` | `audio` | No |

## Checks

| Check | Requirement |
| --- | --- |
| `outside_unchanged` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy` |
| Commands | `espeak-ng`, `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 4096 | 8192 | 16 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Confirm speaker cloning consent is on file, audition voice.wav across both splice boundaries on headphones for natural prosody, loudness match and click-free joins, and verify outside_unchanged is true in voicefill.json.

Use `./art describe voicefill --full` for integrity overrides.

## Results

- A default CUDA run on a 16 GB card (synthetic af_heart take, seed 42) replaced 'channel three' with 'channel seven' at 0.973 speaker cosine similarity, matched -19.21 dBFS active RMS (-0.55 dB gain), joined at -84.3 and -78.3 dBFS sample steps with 0 bit changes across 427,666 outside PCM bytes, and transcribed cleanly with faster-whisper.

## Known issues

- Dry dialogue takes only: background ambience or music present in the input recording drops out during the replaced span.
- Prosody and pitch contour come from the full-take clone prompt, so an isolated one-word punch-in inside rapid speech may differ slightly in inflection.
