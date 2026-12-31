# voicefx

Filter and layer a voice without moving its dialogue or mouth cues.

Run `./art run workflows/artpipe/voicefx.json` for speech through a radio band. Supply `mouth` from lipsync and/or `cues` from voice for unchanged JSON timing tracks.
Use a PCM16 mono or stereo take. Zero-phase filters act before saturation and ring modulation. Blend wet with dry, then add layers.
For creature speech try ring_hz 65 with wet 0.6. Each extra layer adds a delayed dry copy with linear gain and independent ring modulation.
The processed file retains the sample clock and length. Delays stop at the end. Output attenuates only to avoid clipping. dry.wav is byte-identical.

## Example brief

```json
{"goal": "voicefx", "input": "$take", "highpass_hz": 320, "lowpass_hz": 3200, "drive": 3}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe voicefx --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `audio` | Required |  |
| `mouth` | `mouthcues` | Optional | Optional lipsync mouth.json validated and written as UTF-8 without BOM to mouth.json. |
| `cues` | `cues` | Optional | Optional voice cues.json validated and written as UTF-8 without BOM to cues.json. |
| `highpass_hz` | `num` · at least 0 | `0` |  |
| `lowpass_hz` | `num` · at least 0 | `0` | When nonzero, must exceed highpass_hz. |
| `drive` | `num` · at least 0 | `0` | Tanh saturation amount. Zero bypasses. |
| `ring_hz` | `num` · at least 0 | `0` | Ring modulation frequency in Hz (must be below Nyquist, sample_rate/2). |
| `wet` | `num` · 0 to 1 | `1` |  |
| `layers` | `list` | `[]` | Additional dry copies with gain (finite), delay_ms (>= 0, inside take) and optional ring_hz (>= 0, below Nyquist). |

## Outputs

Primary file `voice.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `voice.wav` | `audio` | Yes |
| `dry.wav` | `audio` | Yes |
| `effects.json` | `audioinfo` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `sync` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Compare dry and processed words against closures. Check intelligibility, sibilance and tail cuts.

Use `./art describe voicefx --full` for integrity overrides.
