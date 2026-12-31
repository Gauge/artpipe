# mixpreview

Place dialogue, effects and music on a timeline with bus gains, ducking and peak checks, rendered to a preview mix.

Places dialogue, effects and music WAV clips on a shared timeline with per-bus gains, sidechain ducking and peak/headroom inspection. Omit placements to auto-stage clips or supply explicit placements; emits mix.wav and mix.json.

## Example brief

```json
{"goal": "mixpreview", "dialogue": ["$dialogue"], "effects": ["$effects"], "music": ["$music"], "bus_gains_db": {"dialogue": 0.0, "effects": -3.0, "music": -6.0}, "ducking": {"enabled": true, "reduction_db": 6.0}, "max_peak_dbfs": -0.5}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe mixpreview --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `dialogue` | list of `audio` | Optional | Dialogue bus 16-bit PCM WAV clips. Supply at least one clip across dialogue, effects or music. |
| `effects` | list of `audio` | Optional | Effects (SFX) bus 16-bit PCM WAV clips. |
| `music` | list of `audio` | Optional | Music or ambience bus 16-bit PCM WAV clips. |
| `placements` | `list` | `null` | Optional nonempty timeline placements: {bus, clip, start_s (>=0), gain_db (-60..24), pan (-1..1), fade_in_ms/fade_out_ms (0..10000; default 5/10), loop, duration_s (>0), label}. |
| `sequential` | `bool` | `false` | Play unplaced clips on each bus one after another instead of starting together at 0 s. |
| `bus_gains_db` | `object` | `{"dialogue": 0.0, "effects": 0.0, "music": 0.0}` | Per-bus gain in dB (-60..24) for dialogue, effects and music. |
| `master_gain_db` | `num` · -48 to 24 | `0.0` | Master bus gain in dB applied after summing buses. |
| `ducking` | `object` | `{"enabled": false, "source": "dialogue", "targets": ["music"], "threshold_db": -36.0, "reduction_db": 6.0, "attack_ms": 30.0, "hold_ms": 80.0, "release_ms": 250.0}` | Sidechain ducking envelope configuration (targets cannot include source when enabled; threshold_db -90..0, reduction_db 0..48, attack_ms 0..2000, hold_ms/release_ms 0..5000). |
| `duration_s` | `num` · 0.1 to 600 | `null` | Explicit mix duration in seconds; null fits the latest placement. |
| `sample_rate` | `int` · 8000 to 192000 | `48000` | Output preview WAV sample rate in Hz. |
| `channels` | `int` · `1`, `2` | `2` | Output channel count (1 mono or 2 stereo). |
| `limiter` | `bool` | `false` | Apply transparent peak limiting at ceiling_dbfs; false preserves raw peaks for QA. |
| `ceiling_dbfs` | `num` · -24 to -0.1 | `-1.0` | Peak ceiling in dBFS used when limiter is true. |
| `max_peak_dbfs` | `num` · -60 to 0.0 | `null` | Optional acceptance check: maximum allowed master peak in dBFS. |
| `min_duck_db` | `num` · 0.0 to 48.0 | `null` | Optional acceptance check: minimum measured ducking attenuation in dB. |

## Outputs

Primary file `mix.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `mix.wav` | `audio` | Yes |
| `mix.json` | `mixreport` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `mix_valid` | Structural |
| `peak_dbfs` | <= `max_peak_dbfs` |
| `ducking_applied_db` | >= `min_duck_db` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 16 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Audition dialogue intelligibility, ducking attack/release, SFX placement and headroom at playback speed.

Use `./art describe mixpreview --full` for integrity overrides.
