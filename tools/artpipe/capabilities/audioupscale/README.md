# audioupscale

Upscale narrowband or muffled 8-24 kHz audio to full 48 kHz bandwidth with CPU NovaSR.

Read when: restoring upper harmonics on narrowband 8–24 kHz audio or muffled 48 kHz voice stems (such as 16 kHz `isolate` outputs) to 44.1/48 kHz 16-bit PCM WAV on the processor.

## Usage and options

Uses local `NovaSR` (`models/novasr/NovaSR.safetensors`, 48 KB, Apache-2.0) in float32 NumPy/SciPy with zero video memory:

```sh
./art plan '{"goal":"audioupscale","input":"$speech","sample_rate":48000,"band_merge":true,"seed":17}' --inputs '{"speech":"input/narrow.wav"}' --save upscale-voice
```

`band_merge: true` (default) keeps the phase-exact source baseband below `crossover_hz` (default 7,400 Hz, clamped to `0.45 * input_rate` below 16 kHz) and blends synthesized upper harmonics trimmed by `high_gain_db`, capped at `peak_dbfs` (−1.0 dBFS default). Set `band_merge: false` for raw NovaSR output.

Trained primarily on speech: orchestral/cymbal air on full-mix music is approximate, and consonants lost below 8 kHz cannot be invented.

## Review

Compare input and upscaled.wav on headphones for restored sibilance and air above 8 kHz without metallic lisping, phase hollowness or clipping.

Run `./art describe audioupscale --full` for fields, defaults, outputs and requirements.
