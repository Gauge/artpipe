---
audience: caller
covers: [tools/artpipe/audioloop.py]
verified: 7752c897f
---
# audioloop: a take that loops
Read when: cutting a seamless loop from a recording or generated take

Fields and defaults: `./art describe audioloop`. Runs on the processor on 16- or 24-bit mono/stereo PCM WAV, or try `./art run workflows/artpipe/audioloop.json`:

```sh
./art make audioloop '{"input":"input/take.wav","bpm":120,"bars":4,"crossfade_ms":60}'
./art plan '{"goal":"ambienceloop","prompt":"A steady distant waterfall","seconds":8,"seed":42}'
```

## Modes, blending and filtering

- `mode=auto` estimates a steady 60–180 BPM pulse; weak pulses fall back to `ambience` unless a bar grid is requested (`mode=music` or an explicit grid requires a pulse or `bpm`). Pin a grid with `beats_per_bar` (default 4) and `bars`, an ambience length with `seconds`, or the first frame with `start_sample` (automatic accent alignment runs when `start_sample` is omitted).
- `crossfade_ms` (0–5000, default 80; `0` disables blending) blends up to one quarter of the loop using available overlap (≤3 ms endpoint match without overlap). Adding `"audioloop":{}` to `score` or `foley` (built into `ambienceloop`) renders extra material and checks the loop.
- Non-split ambience defaults `highpass_hz` to 80 Hz (keep 80 for wind, water and engines); `highpass_hz: "auto"` (requires `mode: "ambience"`) raises it to 300 Hz when >20% of loudness sits in 60–260 Hz hum. Generate several takes and choose with [soundpick](../../../tools/artpipe/capabilities/soundpick/README.md).
- `overlap: true` (ambience only, without `split` or `start_sample`, and with spare sound of at least a quarter of the loop) blends a half-cycle staggered window to hide short repeats; `target_lufs` (−70 to −5) adjusts loudness.
- Writes `loop.wav` (source sample rate) and `audio.json` (`loop_samples` exclusive end); pass `@id` to `audiopack` or add `"audiopack":{}` to the brief. Check `wavcheck` and audition several repeats (pulse estimates can halve or double tempo).

## Synchronized sections

```sh
./art plan '{"goal":"audioloop","input":"input/mix.wav","stems":["input/bass.wav","input/keys.wav"],"split":true,"start_sample":96000,"bpm":120,"bars":2,"crossfade_ms":0}'
./art plan '{"goal":"adaptive","stems":["input/bass.wav","input/keys.wav"],"bpm":120,"bars":4,"sustain_bars":[1,3],"pad_mode":"loop","target_rms_db":-18}'
```

With `split: true`, leave audio before and after the loop; `stems` requires `split: true` and matching length, rate, channels and PCM depth (`crossfade_ms: 0` reconstructs the original exactly). [adaptive](../../../tools/artpipe/capabilities/adaptive/README.md) requires `stems`, `bpm` and `bars`; `sustain_bars` selects zero-based interior bar bounds without blending, `pad_mode` pads short stems with `silence` (default) or `loop` (audition joins), and `target_rms_db` (−60 to −3 dBFS, peak-limited to −1 dBFS) normalizes per stem.

Both write `parts/mix/{intro,sustain,release}.wav` (plus `parts/0`, `parts/1`, … for stems). Check bounds, join jumps and reconstruction peak error in `audio.json` or `layers.json` (`audioloop` compares summed stems to the mix; `adaptive` compares their average to the preview unless `stem_gain` is set; nonzero error signals phase, balance or processing differences), and audition downbeats and repeated sustains.
