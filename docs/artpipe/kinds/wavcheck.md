---
audience: caller
covers: [tools/artpipe/wavcheck*.py]
verified: 7752c897f
---
# wavcheck: is this WAV sound
Read when: reading a WAV quality report or checking loop and tempo alignment

`wavcheck` is a read-only processor step (NumPy + FFmpeg) inspecting mono or stereo 16-/24-bit PCM and float32 WAV files and writing `wavcheck.json`. Fields and defaults: `./art describe wavcheck`. `workflows/artpipe/wavcheck.json` uses an `$audio` slot (80 BPM, 4 beats per bar, `loop=true`):

```sh
./art make wavcheck '{"input":"path/to/clip.wav","bpm":80,"beats_per_bar":4,"loop":true}'
```

## Report fields (`wavcheck.json`)

- **Integrity and levels:** unreadable, compressed, empty, truncated, >2-channel or unsupported-depth files stop the step, so a report always has `integrity_ok: true`. Reports `bits`, `channels`, `sample_rate`, `frames`, `seconds`, `peak`/`peak_dbfs`, `rms`/`rms_dbfs`, `silent` (`peak < 1e-4` or `rms < 1e-5`), `hard_clipping` and `clipped_samples`.
- **Loudness (EBU R128):** `integrated_lufs` (`null` below the gate or under 400 ms) and `true_peak_dbtp` (`null` for silence) via FFmpeg; optional `true_peak_dbtp` sets `ceiling_dbtp` and warns if exceeded.
- **Mono downmix (stereo):** L/R correlation, `mono_to_stereo_ratio`, `level_change_db` and `cancellation_risk` (`low`, `moderate`, `high`, `none`).
- **Loop seam (`loop`):** inspects embedded `smpl` loops by default (`true` checks end-to-start on unmarked WAVs, `false` skips). Reports `boundary_jump`, `click_risk` (warns at `>= 0.05`), and on non-silent loops (`>= 4 s`, `>= 8 kHz`) `max_band_delta_db` and `timbre_shift_risk` (warns at `>= 12 dB`).
- **Tempo grid (`bpm` set):** compares length against user-supplied `bpm` and `beats_per_bar` (default 4; no beat inference), reporting `nearest_bars`, `drift_samples`, `drift_ms` and `on_grid` (warns at `|drift_ms| > 5.0 ms`).
- **Bar switch (`reference` + `bpm`):** compares input/reference loudness and per-bar jumps (`relation_preserved`, `click_risk`, `click_bars`).

## Limitations

Any warning sets `ok` to false while `integrity_ok` stays true; verify intentional changes when `timbre_shift_risk` triggers. FLAC, MP3 and >2 channels are unsupported. `wavcheck` never modifies audio; see [audiopack](audiopack.md) for mastering and formats.
