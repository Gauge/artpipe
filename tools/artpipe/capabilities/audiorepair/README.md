# audiorepair

Repair clipped peaks, clicks, mains hum and broadband hiss at full 48 kHz bandwidth.

Repair common recording and synthesis defects on speech, SFX, ambience and music at the source sample rate (including full 48 kHz bandwidth) without downsampling.
DC offset is removed first, followed by float32 autoregressive declipping (`adeclip`) when `declip` is true and clipped/near-full-scale samples exist, impulsive click/pop interpolation (`adeclick`), full-band FFT noise reduction (`afftdn` at `denoise_db`, or DeepFilterNet3 for speech with `engine: deepfilternet3`), zero-phase mains hum notching and optional subsonic rumble filtering (`highpass_hz`).
The notch at the specified fundamental is applied when `hum_hz` is set. At higher multiples it keeps a tone that exceeds the fundamental by about 6 dB in any analysed window and channel, above a −50 dBFS peak. Very short takes skip higher multiples. `hum_notches_skipped` lists the frequencies and reasons in `audiorepair.json`. Check the take if wanted sound shares the specified fundamental or is quieter than the threshold.
Reconstructed peaks above `peak_dbfs` are attenuated cleanly before 16-bit PCM export so declipped waveforms never re-clip, preserving exact sample rate, channel count and frame count. Heavy non-stationary background music or crowd noise requires neural separation (`isolate`). Severe flat-top clipping can lose harmonics, and aggressive `denoise_db` (>24 dB) can add musical-noise warble on quiet tails.

## Example brief

```json
{"goal": "audiorepair", "input": "$take", "declip": true, "declick": true, "denoise_db": 14, "hum_hz": 60}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe audiorepair --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `audio` | Required | 16- or 24-bit mono or stereo PCM WAV take to repair. |
| `declip` | `bool` | `true` | Reconstruct hard-clipped plateaus in float32 before headroom-safe quantization. |
| `declick` | `bool` | `true` | Remove impulsive clicks, pops and mouth ticks. |
| `denoise_db` | `num` · 0 to 48 | `12.0` | Full-band FFT spectral noise reduction in dB (0 bypasses). |
| `noise_floor_db` | `num` · -80 to -20 | `null` | Noise floor in dBFS for spectral denoise; auto-estimated from quiet frames when omitted. |
| `hum_hz` | `num` · 0 to 400 | `0` | Mains hum fundamental in Hz (e.g. 50 or 60) to notch; 0 bypasses. |
| `hum_harmonics` | `int` · 1 to 8 | `4` | Number of mains multiples to consider, including the specified fundamental. Strong program tones at higher multiples are protected. |
| `highpass_hz` | `num` · 0 to 1000 | `0` | Optional zero-phase highpass cutoff in Hz for subsonic rumble; 0 bypasses. |
| `peak_dbfs` | `num` · -24 to -0.1 | `-1.5` | Peak ceiling in dBFS. |
| `normalize` | `bool` | `false` | Normalize output peak to peak_dbfs; otherwise attenuates only when signal exceeds peak_dbfs. |
| `engine` | `str` · `"afftdn"`, `"deepfilternet3"` | `"afftdn"` | What removes the noise: afftdn is a filter for any sound. deepfilternet3 is a 48 kHz speech model that takes everything else out; denoise_db limits how far it lowers the rest, 48 means no limit. |

## Outputs

Primary file `repaired.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `repaired.wav` | `audio` | Yes |
| `audiorepair.json` | `audioinfo` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `clean_clock` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy` |
| Commands | `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 8 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Compare input and repaired.wav on headphones for vanished clicks/hum/hiss, natural sibilance above 8 kHz, and restored peak transients without pumping.

Use `./art describe audiorepair --full` for integrity overrides.
