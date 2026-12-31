# sampleedit

Split takes at onsets, trim noise, preserve attacks and tails, and export one-shots and ambience beds.

Read when: splitting a 16-bit PCM WAV take into onset-trimmed one-shots, trimming a loopable ambience bed, or aligning layered one-shot components (`sampleedit.json`, `exports/`).

## Modes and usage

Choose `mode`: `oneshot` (default, exports under `exports/oneshots/`), `ambience` (`exports/beds/` with equal-power `bed_crossfade_ms`), or `both`:

```sh
./art plan '{"goal":"sampleedit","input":"$audio","mode":"both","attack_pad_ms":10,"tail_pad_ms":120,"seed":17}' --inputs '{"audio":"input/take.wav"}' --save split-sfx
```

Onset detection estimates noise floor automatically unless `noise_floor_db` is set (`threshold_margin_db`, `onset_flux_ratio`, `min_gap_ms`, `min_clip_ms`, `max_clips`). Set `normalize: true` to target `peak_dbfs` (default false preserves source dynamics); optional `min_clips` and `max_clipped` gate the run.

## Layered one-shots

To align multiple sounds as one shot instead of splitting, supply `components`, `layers` (one entry per input then component; requires `mode: "oneshot"` and `ffmpeg`) to export aligned dry layers and `mix.wav` under `exports/layers/`. See [sfxvar](../../../../docs/artpipe/kinds/sfxvar.md).

## Review

Audition split attacks, tail cutoffs, noise trim and ambience loop seam at playback speed.

Run `./art describe sampleedit --full` for fields, defaults, outputs and requirements.
