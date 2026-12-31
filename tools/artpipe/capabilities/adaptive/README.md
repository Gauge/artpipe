# adaptive

Align stems to a common bar grid and render stereo stingers.

Read when: aligning music stems to one bar grid, exporting intro/sustain/release sections, and keeping stereo stingers with full tails.

## Usage and options

Supply `stems`, `bpm` and `bars` (optional `meter` default `[4, 4]`, optional `stingers`, signed 48 kHz frame `offsets`, and `sustain_bars: [first, end)` zero-based interior bounds for `parts/mix/{intro,sustain,release}.wav` and per-stem `parts/N/`):

```sh
./art plan '{"goal":"adaptive","stems":["$base","$layer"],"stingers":["$accent"],"bpm":120,"bars":4,"pad_mode":"silence","seed":17}' --inputs '{"base":"input/base.wav","layer":"input/layer.wav","accent":"input/stinger.wav"}' --save adaptive-cue
```

Short stems pad with `pad_mode: "silence"` (default) or `"loop"`. Optional `target_rms_db` (−60 to −3 dBFS, peak-limited to −1 dBFS) normalizes per stem. `preview.wav` averages aligned stems (`1/N`) unless `stem_gain` sets a fixed shared-stem gain; stingers keep their full tails. Check offsets, lengths and reconstruction error in `layers.json`.

## Review

Check downbeats, stem alignment and one-shot tails.

Run `./art describe adaptive --full` for fields, defaults, outputs and requirements.

## Known issues

- Dry stems levelled to the same RMS can gate off between notes without natural pad, intro build or release tail; audition transitions and mixes.
