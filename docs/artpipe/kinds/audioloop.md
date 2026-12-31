---
audience: caller
covers: [tools/artpipe/audioloop.py]
verified: 4f35f1ff4
---
# audioloop: a take that loops
Read when: cutting a seamless loop from a recording or a generated take

Run `./art run workflows/artpipe/audioloop.json` for a generated score, or process an existing 16- or 24-bit mono or stereo PCM WAV on the CPU.

```sh
./art make audioloop '{"input":"input/take.wav","bpm":120,"bars":4,"crossfade_ms":60}'
./art plan '{"goal":"foley","prompt":"Continuous light rain","seconds":6,"audioloop":{"crossfade_ms":160},"seed":41}'
./art plan '{"goal":"ambienceloop","prompt":"A steady distant waterfall","seconds":8,"seed":42}'
```

- `mode=auto` estimates a steady pulse (60–180 BPM) by NumPy onset autocorrelation. Weak pulses fall back to ambience only when no bar grid is requested. `mode=music` requires a pulse or supplied `bpm`; a requested grid without a pulse also requires `bpm`. Use `beats_per_bar` (default 4) and `bars` to pin a grid.
- Automatic accent alignment uses a recurring accent only when `start_sample` is absent and nonzero onset data are available; music takes whole bars. `mode=ambience` searches without a grid. Use `seconds` for an exact ambience duration or `start_sample` to pin the first frame in either mode.
- `crossfade_ms` (0–5000, default 80) blends the lead-in before a music attack or folds the ambience tail over the start. It uses up to a quarter of the loop and available overlap. Without overlap, the last 3 ms or less approach the first sample. Zero disables blending.
- Add `"audioloop":{}` to `score` or `foley` to render extra material, preserve the take, and check the extracted loop. The `ambienceloop` goal includes this step.
- When `highpass_hz` is omitted in non-split `mode=ambience`, or in non-split auto fallback without `seconds` or `start_sample`, the rumble filter defaults to 80 Hz. `highpass_hz:"auto"` requires `mode:"ambience"`; generated quiet air often hums at 80–200 Hz, and `"auto"` raises the filter to 300 Hz when more than a fifth of the loudness lies at 60–260 Hz. Keep 80 for wind, water and engines. Draw several takes and choose with [soundpick](../../../tools/artpipe/capabilities/soundpick/README.md).
- Set `overlap: true` on a non-split ambience loop (when the source has enough spare room) to blend a staggered second window half a cycle out of phase so short pulses do not repeat noticeably. Optional `target_lufs` (`-70` to `-5`) adjusts loudness toward that target.
- `loop.wav` retains the source rate. Its sibling `audio.json` records source cuts and output `loop_samples` in frames with exclusive ends. Pass `@id` to `audiopack` for tags or include `"audiopack":{}` in the brief.
- Check `wavcheck` and audition several repeats. Pulse estimates can halve or double the tempo, and exact length alone cannot ensure musical continuity.

## Synchronized sections

```json
{"goal":"audioloop","input":"input/mix.wav","stems":["input/bass.wav","input/keys.wav"],"split":true,"start_sample":96000,"bpm":120,"bars":2,"crossfade_ms":0}
{"goal":"adaptive","stems":["input/bass.wav","input/keys.wav"],"bpm":120,"bars":4,"sustain_bars":[1,3]}
```

With `split`, leave audio before and after the selected loop. For audioloop, `stems` requires `split:true` and a nonempty list; stems must match mix length, rate, channels and PCM depth. One cut and blend apply to all. Use zero crossfade to reconstruct the original exactly. [Adaptive](../../../tools/artpipe/capabilities/adaptive/README.md) requires `stems`, `bpm` and `bars`. With Adaptive, `sustain_bars` selects interior zero-based bars with an exclusive end after normal offset, pad and trim operations. The cuts follow the bar grid without blending.

Adaptive also takes `pad_mode`, which pads a short stem with `silence` (default) or loops it to
fill the bar grid, and an optional per-stem `target_rms_db` in −60..−3 dBFS, peak-limited to
−1 dBFS. Looping a stem changes its timing, so audition the join before delivery.

```sh
./art plan '{"goal":"adaptive","stems":["input/bass.wav"],"bpm":120,"bars":4,"pad_mode":"loop","target_rms_db":-18}'
```

Audioloop exports these parts only with `split`; Adaptive exports them only with `sustain_bars`. They write `parts/mix/{intro,sustain,release}.wav`, and with stems the same three files under `parts/0`, `parts/1` and so on. Check the sample bounds, join jumps, edit error and reconstruction peak error in `audio.json` or `layers.json`; reconstruction peak error is reported when stems are present. Audioloop compares the sum of stems to the supplied mix. Adaptive compares their average to the preview by default (unless `stem_gain` is set). A nonzero error can indicate phase, balance or processing differences. Check the downbeat and audition repeated sustains before release.
