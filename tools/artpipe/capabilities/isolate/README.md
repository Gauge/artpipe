# isolate

Separate speech from backgrounds or recover drums, bass, other instruments and vocals.

Read when: separating speech from backgrounds or splitting an approved 16-bit PCM WAV music mix into `drums.wav`, `bass.wav`, `other.wav` and `voice.wav` on the processor.

## Modes and engines

- **`mode: "speech"` (default):** runs `deepfilternet3` (48 kHz default) or `gtcrn` (16 kHz), writing `voice.wav`, `harmonic.wav` and `percussive.wav`. Optional aligned dry `reference` scores SDR and lag (`min_sdr_db`).
- **`mode: "music"`:** runs `bsroformer` (default, 4–10 s per second of audio on one thread) or `htdemucs` (4–5x faster, slightly more bleed) on an approved mix. Optional `references` (four aligned clean WAVs in `drums, bass, other, voice` order; use silence for missing parts) scores SDR and gates the weakest non-silent stem via `min_sdr_db`.

```sh
./art plan '{"goal":"isolate","mode":"music","input":"$audio","engine":"htdemucs","seed":17}' --inputs '{"audio":"input/mix.wav"}' --save split-mix
```

All stems return to the source sample clock and share the gain logged in `isolation.json` (divide by common gain before summing). Inspect `isolation.json` for correlation and bleed; small residuals do not rule out bleed.

## Review

Compare soloed stems and their sum to the known parts for bleed, lost attacks and smearing.

Run `./art describe isolate --full` for fields, defaults, outputs and requirements.

## Known issues

- Separated stems can retain bleed from drums, consonants or melody and soften bass attacks or drum tails.
