---
audience: caller
covers: [tools/artpipe/wavcheck*.py]
verified: 4f35f1ff4
---
# wavcheck: is this WAV sound
Read when: reading a WAV report

`wavcheck` uses NumPy and FFmpeg on the CPU to inspect mono/stereo WAV files (16- or 24-bit PCM and float32) and write `wavcheck.json` without modifying audio.

## Usage and defaults

`workflows/artpipe/wavcheck.json` expects an `$audio` input slot (defaulting to `80` BPM, `4` beats per bar, `loop=true`).

```sh
./art make wavcheck '{"input":"path/to/clip.wav","bpm":80,"beats_per_bar":4,"loop":true}'
```

| Field | Required | Default | Notes |
| --- | --- | --- | --- |
| `input` | Yes | — | Path to a supported WAV file (16/24-bit PCM or float32), slot (`$audio`), prior audio step or `@pack/master.wav` |
| `bpm` | No | — | Supplied tempo in `(0, 1000]`; enables nearest whole-bar sample drift check |
| `beats_per_bar` | No | `4` | Integer in `1..32` used with `bpm` to compute samples per bar |
| `loop` | No | Auto | Checks an embedded forward `smpl` loop. Use `true` to also check unmarked files end to start, or `false` to skip |
| `reference` | No | — | Audio path, slot or prior-step reference for bar-switch checks; requires `bpm` |
| `true_peak_dbtp` | No | — | True-peak ceiling in `[-60, 0]`; sets `ceiling_dbtp` and warns when the measured input true peak exceeds it, and when a compatible reference true peak exceeds it |

## Report fields (`wavcheck.json`)

- **Integrity** checks reject unreadable, compressed, empty or truncated files and unsupported channel counts or bit depths.
- **Levels and flags** include `bits`, `channels`, `sample_rate`, `frames`, `seconds`, `peak`/`peak_dbfs`, `rms`/`rms_dbfs`, `silent` (`peak < 1e-4` or `rms < 1e-5`), `hard_clipping` and `clipped_samples` (full scale at either depth).
- **EBU R128** reports `integrated_lufs` and `true_peak_dbtp` from FFmpeg. Unmeasurable values are `null`, including integrated loudness below the gate or on clips shorter than 400 ms.
- **Mono downmix (stereo only)**: L/R correlation, `mono_to_stereo_ratio`, `level_change_db`, and `cancellation_risk` (`low`, `moderate`, `high`, or `none` when silent) for checking 3D point-source compatibility.
- **Loop seam** compares the last and first frames of `loop.loop_samples` (end exclusive) via `boundary_jump`, `boundary_jump_pcm`, `boundary_jump_dbfs` and `click_risk` (warns at `>= 0.05`), and on non-silent loops (`>= 4 s`, sample rate at least 8 kHz) checks end-vs-start per-band energy via `band_delta_db`, `max_band_delta_db` and `timbre_shift_risk` (warns at `>= 12 dB`).
- **Tempo grid (`bpm` set)**: `samples_per_bar`, `exact_bars`, `nearest_bars` (`>= 1`), `target_frames`, signed `drift_samples`, `drift_ms`, and `on_grid` (warns when `|drift_ms| > 5.0 ms`).
- **Bar switch (`reference` set)**: with `bpm`, `bar_switch` compares input/reference loudness and per-bar boundary jumps and reports `relation_preserved`, `click_risk` and `click_bars` (or incompatibility metadata for shape/rate mismatches).

## Limitations

- Listen for intentional changes when `timbre_shift_risk` is true; the 12 dB threshold is a heuristic, not a musical judgment. A warning sets `ok` to false and leaves `integrity_ok` true.

- FLAC, MP3 and more than two channels are unsupported.
- No musical beat or downbeat inference; tempo checks compare clip length against user-supplied `bpm` and `beats_per_bar`.
- Read-only inspection: never trims, fades, normalizes, or rewrites audio.
- Audition timbre and loop continuity in the engine. See [audiopack](audiopack.md) for mastering and file formats.
