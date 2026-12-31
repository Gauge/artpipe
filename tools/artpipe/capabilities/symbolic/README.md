# symbolic

Write a multitrack MIDI score and render synchronized instrument stems.

Read when: composing an exact bar-grid MIDI score (`score.mid`, `score.json`, `mix.wav` and `stems/NAME.wav`) rendered on the processor.

## Setup, score structure and synthesis

Install FluidR3Mono SoundFont (MIT) and TinySoundFont (MIT) with `./art install symbolic` (licence details via `./art models symbolic-soundfont`). Name up to 15 melodic parts (`program` 0–127) plus at most one `drums: true` part (GM channel 10) in `instruments`; every part needs at least one note. Organize `sections` by 1-bar chord progression (`[start, duration, key, velocity]` in quarter notes within `0..beats`, keys 0–127, velocities 1–127):

```sh
./art plan '{"goal":"symbolic","bpm":120,"meter":[4,4],"instruments":{"lead":{"program":11,"gain":0.34},"bass":{"program":32,"gain":0.24}},"sections":[{"name":"Dm","bars":1,"notes":{"lead":[[0,1,62,82],[2,1.9,69,86]],"bass":[[0,1.9,38,82],[2,1.9,45,76]]}}],"seed":17}' --save motif
```

`synth: "soundfont"` (default) supports `guitar_body` and `velocity_lowpass`; `synth: "additive"` computes harmonic tones (`harmonics`, `attack_ms`, `release_ms`, ignoring `program`). `loop: true` (default) wraps ringing release tails cleanly into the bar-grid start (`loop: false` for one-shots). Optional `events` (`{bar, quarter?, bpm?, meter?}`) change meter at bar starts or tempo at quarter offsets. For calm/urgent interactive stems (`workflows/artpipe/chains/chain_music.json`), add rhythmic `pulse`/`drums` on identical chord sections and combine `stems/*.wav` in `adaptive`.

## Review

Compare markers and note releases with the rendered stems. Check polyphonic headroom.

Run `./art describe symbolic --full` for fields, defaults, outputs and requirements.

## Known issues

- SoundFont release tails can ring past the stop boundary; check loop endings and pad bars when needed.
