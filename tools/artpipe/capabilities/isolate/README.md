# isolate

Separate speech from backgrounds or recover drums, bass, other instruments and vocals.

Use mono or stereo PCM16 WAV. DeepFilterNet3 estimates denoised speech at 48 kHz per channel; `"engine":"gtcrn"` works at 16 kHz. Median masks split the residual into sustained and transient sounds, approximate music and effects only. All stems retain the source clock and share the gain in isolation.json. Pairwise correlation indicates possible bleed. Supply an aligned dry voice to measure SDR and lag and enable min_sdr_db. For genuinely empty stems set integrity.audible to false.

Set `"mode":"music"` for Mini-BS-RoFormer on the processor, 4 to 10 s for each second of music on one thread. `"engine":"htdemucs"` is four to five times faster with a little more bleed. Both return `drums.wav`, `bass.wav`, `other.wav` and `voice.wav` (vocals). Work only with an approved mix. The speech default returns `voice.wav`, `harmonic.wav` and `percussive.wav`.
Use e.g. `{"goal":"isolate","mode":"music","input":"input/mix.wav","references":["input/drums.wav","input/bass.wav","input/other.wav","input/voice.wav"]}`. Omit references to separate without scoring. Match length, channel count and rate. Use silence for missing parts.
Both models use overlapping 44.1 kHz stereo windows. Mono is duplicated then folded back. Files return to the source clock. Divide by the common gain before summing. The sum is measured without forcing it to match. A small residual does not rule out bleed.
With music references, min_sdr_db gates the weakest non-silent target. Compare each estimate with its clean stem using SDR and lag. Bleed is the RMS of other sources fitted jointly by least squares, relative to clean target RMS. Artifact RMS measures what the fit cannot explain. Correlated stems make attribution unreliable. Null ratios indicate silence or ambiguity. Listen for lost attacks, smearing and leaked notes.

## Example brief

```json
{"goal": "isolate", "input": "$audio"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe isolate --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `audio` | Required |  |
| `reference` | `audio` | Optional | Optional aligned clean voice WAV. |
| `references` | list of `audio` | Optional | Music evaluation only. Four aligned clean WAVs in drums, bass, other, voice order. |
| `min_sdr_db` | `num` | `null` |  |
| `mode` | `str` · `"speech"`, `"music"` | `"speech"` |  |
| `engine` | `str` · `"deepfilternet3"`, `"gtcrn"`, `"bsroformer"`, `"htdemucs"` | `null` | Speech: deepfilternet3 (48 kHz, taken when left out) or gtcrn (16 kHz). Music: bsroformer (taken when left out) or htdemucs, four to five times faster. |

## Outputs

Primary file `voice.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `voice.wav` | `audio` | Yes |
| `isolation.json` | `audioinfo` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `sdr_db` | >= `min_sdr_db` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `onnxruntime` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2048 | 3 | 2 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models deepfilternet3, gtcrn, bsroformer, htdemucs

## Review

Compare soloed stems and their sum to the known parts for bleed, lost attacks and smearing.

Use `./art describe isolate --full` for integrity overrides.

## Known issues

- Separated stems can retain bleed from drums, consonants or melody and soften bass attacks or drum tails.
