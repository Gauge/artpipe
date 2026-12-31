# audioupscale

Upscale narrowband or muffled 8-24 kHz audio to full 48 kHz bandwidth with CPU NovaSR.

Extend narrowband 8-24 kHz recordings or muffled 48 kHz voice stems (such as 16 kHz-internal `isolate` speech outputs) to crisp 44.1/48 kHz PCM16 WAV on the CPU in milliseconds.
NovaSR (`models/novasr/NovaSR.safetensors`, 48 KB Apache-2.0, Copyright Yatharth Sharma) runs a compact BigVGAN SnakeBeta anti-aliased harmonic resynthesis pass from 16 kHz to 48 kHz per channel in pure float32 NumPy/SciPy without GPU VRAM.
With `band_merge` enabled (default), a zero-phase 4th-order crossover keeps the original phase-exact baseband below `crossover_hz` (clamped to `0.45 * input_rate` for <16 kHz telephony inputs) and adds only the synthesized upper sibilants and harmonics above `crossover_hz`, trimmed by `high_gain_db`. Set `band_merge: false` to output the raw NovaSR waveform directly.
Limits: trained primarily on speech harmonics, so cymbal/orchestral air on full-mix music is approximate and unvoiced consonants missing completely in <8 kHz codecs cannot recover lost phonetic detail.

## Example brief

```json
{"goal": "audioupscale", "input": "$speech", "sample_rate": 48000, "band_merge": true}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe audioupscale --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `audio` | Required | Mono or stereo audio file (4-192 kHz, including narrowband 48 kHz outputs such as speech isolate). |
| `engine` | `str` · `"novasr"` | `"novasr"` | Bandwidth-extension engine. |
| `sample_rate` | `int` · `44100`, `48000` | `48000` | Target output sample rate in Hz. |
| `band_merge` | `bool` | `true` | Preserve phase-exact source baseband below crossover_hz and blend synthesized NovaSR upper harmonics above it. |
| `crossover_hz` | `num` · 2500 to 8000 | `7400.0` | Zero-phase crossover frequency in Hz when band_merge is true (automatically clamped to 0.45 * input_rate for <16 kHz sources). |
| `high_gain_db` | `num` · -18.0 to 12.0 | `0.0` | Gain trim in dB applied to the synthesized high-frequency harmonic band when band_merge is true. |
| `peak_dbfs` | `num` · -24.0 to -0.1 | `-1.0` | Safety peak ceiling in dBFS. |

## Outputs

Primary file `upscaled.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `upscaled.wav` | `audio` | Yes |
| `audioupscale.json` | `audioinfo` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `clean_clock` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy` |
| Commands | `ffmpeg`, `ffprobe` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 8 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models novasr

## Review

Compare input and upscaled.wav on headphones for restored sibilance and air above 8 kHz without metallic lisping, phase hollowness or clipping.

Use `./art describe audioupscale --full` for integrity overrides.
