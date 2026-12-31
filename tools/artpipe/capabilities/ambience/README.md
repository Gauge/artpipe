# ambience

Schedule looping beds and scattered one-shots with evolving levels and stereo position.

Read when: layering loop-ready 16-bit PCM WAV beds and scattered one-shots into a timed stereo ambience mix (`mix.wav`, `events.json`).

## Usage and layer rules

Plan the bundled example with `./art plan workflows/artpipe/ambience.json --inputs '{"bed":"input/bed.wav","chime":"input/chime.wav"}'`, or pass `samples`, `seconds` and `layers` directly:

```sh
./art plan '{"goal":"ambience","samples":["$bed","$chime"],"seconds":60,"layers":[{"clips":[0],"pan":-0.2},{"clips":[1],"pan":0.45,"interval_s":[4,12]}],"seed":17}' --inputs '{"bed":"input/bed.wav","chime":"input/chime.wav"}' --save room-bed
```

Each layer indexes `samples` from zero, sets `pan` (−1 to 1, default 0), optional `interval_s: [min, max]` for non-repeating scattered one-shots (omit to loop a bed), and optional `envelope` (`[[seconds, linear_gain], ...]`). `highpass_hz` defaults to 80 Hz (`0` keeps sub-bass) and `target_lufs` defaults to −26 LUFS (`0` keeps peak-capped unity).

Quiet clips below −20 dBFS (above 0.0001 full scale) are boosted automatically (logged in `events.json`; clips below −40 dBFS warn because noise rises too — do not feed `airnoise` room tone here). Mix and stems share one attenuation.

## Review

Listen across joins and transitions. Compare the stem sum with the mix. Watch for distracting repetitions.

Run `./art describe ambience --full` for fields, defaults, outputs and requirements.
