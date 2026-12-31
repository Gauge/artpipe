---
audience: caller
covers: [tools/artpipe/sfxvar.py]
verified: 7752c897f
---
# sfxvar: variations of one sound
Read when: avoiding identical sound repeats, or layering aligned one-shots

Fields and defaults: `./art describe sfxvar`. `sfxvar` generates `count` (default 6) seeded variations from one or more WAV `input` paths using FFmpeg pitch shift (`pitch_cents`), independent time stretch (`stretch`), spectral tilt (`eq_tilt_db`), NumPy transient layering (`transient_mix`) and head trims (`start_offset_ms`), writing `variations.json` (`weight`, `probability`, `playback.no_repeat`).

```sh
./art make sfxvar '{"input":"path/to/foley.wav","count":6,"pitch_cents":150,"stretch":0.1,"eq_tilt_db":3,"no_repeat":2,"seed":42}'
./art run workflows/artpipe/sfxvar.json
```

## Aligned one-shots

```sh
./art plan '{"goal":"sampleedit","input":"input/tap.wav","components":["input/bell.wav"],"layers":[{},{"attack_sample":150,"offset_ms":3,"gain_db":-6,"pitch_cents":120,"fade_out_ms":50}]}'
./art plan '{"goal":"sfxvar","input":["input/tap.wav","input/bell.wav"],"layers":[{},{"offset_ms":-2,"fade_in_ms":1}],"count":3,"seed":17}'
```

Pass one `layers` entry per input in order (at least two inputs; for [sampleedit](../../../tools/artpipe/capabilities/sampleedit/README.md), `input` plus `components` with `mode: "oneshot"` treats them as one shot instead of splitting). `sfxvar` varies the combined shot and defaults to zero head trim when layering. Omitted `attack_sample` uses the first sample reaching 10% of that layer's peak. Layer `offset_ms` is signed, `start_offset_ms` is nonnegative, `pitch_cents` also changes duration, and fades run from outer edges.

Adjusted dry layers and `mix.wav` share one clock under `exports/layers/` (`sampleedit`) or `layers/` (`sfxvar`), sized to the latest layer end. Check reports for attack spread, attenuation, cancellation risk, levels and clipping in the final 10 ms; audition leads and tails by ear.
