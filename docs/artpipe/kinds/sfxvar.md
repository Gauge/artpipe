---
audience: caller
covers: [tools/artpipe/sfxvar.py]
verified: 4f35f1ff4
---
# sfxvar: variations of one sound
Read when: avoiding the same footstep twice, or layering one-shots

- **`sfxvar`**: generates `count` (default `6`) seeded variations from one or more WAV `input` paths using FFmpeg pitch shift (`pitch_cents`), independent time stretch (`stretch`), spectral tilt (`eq_tilt_db`), NumPy onset transient layering (`transient_mix`), and head trims (`start_offset_ms`). Writes `variations.json` with per-variation `weight` and normalized `probability` values, plus `playback.no_repeat` hints.

```sh
./art make sfxvar '{"input":"path/to/foley.wav","count":6,"pitch_cents":150,"stretch":0.1,"eq_tilt_db":3,"no_repeat":2,"seed":42}'
./art run workflows/artpipe/sfxvar.json
```

## Aligned one-shots

```json
{"goal":"sampleedit","input":"input/tap.wav","components":["input/bell.wav"],"layers":[{},{"attack_sample":150,"offset_ms":3,"gain_db":-6,"pitch_cents":120,"fade_out_ms":50}]}
{"goal":"sfxvar","input":["input/tap.wav","input/bell.wav"],"layers":[{},{"offset_ms":-2,"fade_in_ms":1}],"count":3,"seed":17}
```

Supply one `layers` object per input in source order (for [sampleedit](../../../tools/artpipe/capabilities/sampleedit/README.md), `input` followed by `components`), with at least two inputs when layering. `input` is required; all per-layer controls are optional. `sampleedit` requires `layers` and `mode: "oneshot"` when `components` is present, and treats the input and components as one shot in place of splitting. Sfxvar creates variations from the combined shot and defaults to zero head trim when layering. An omitted attack is the first sample reaching 10% of that component’s peak. Layer `offset_ms` values are signed; `start_offset_ms` is a nonnegative head trim. Layer `pitch_cents` shifts also change duration. Fades start at the outer edges. FFmpeg handles rate and pitch changes.

Dry, individually adjusted layers and `mix.wav` share a clock under `exports/layers/` for Sampleedit or `layers/` for Sfxvar. The latest layer end sets the mix length. Reports include attack spread, common attenuation, summed energy relative to independent layers, cancellation risk, final levels, and whether any source had full-scale samples in its last 10 ms. Check noisy leads and abrupt ends by ear.
