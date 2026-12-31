# mixpreview

Place dialogue, effects and music on a timeline with bus gains, ducking and peak checks, rendered to a preview mix.

Read when: staging dialogue, sound effects and music 16-bit PCM WAV clips on a shared timeline with per-bus gains, sidechain ducking and peak checks (`mix.wav`, `mix.json`).

## Buses, placements and ducking

Supply at least one clip across `dialogue`, `effects` and `music`. Omit `placements` to auto-stage clips at `0 s` (or end-to-end with `sequential: true`), or give explicit `placements` (`{bus, clip, start_s, gain_db, pan, fade_in_ms, fade_out_ms, loop, duration_s, label}`):

```sh
./art plan '{"goal":"mixpreview","dialogue":["$dialogue"],"effects":["$effects"],"music":["$music"],"bus_gains_db":{"dialogue":0,"effects":-3,"music":-6},"ducking":{"enabled":true,"reduction_db":6},"max_peak_dbfs":-0.5,"seed":17}' --inputs '{"dialogue":"input/voice.wav","effects":"input/sfx.wav","music":"input/bed.wav"}' --save rough-mix
```

When `ducking.enabled` is true, `targets` cannot include `source`. `limiter` defaults to false to preserve raw peaks for inspection (`ceiling_dbfs` −1.0 when enabled); optional `max_peak_dbfs` and `min_duck_db` gate the rendered mix.

## Review

Audition dialogue intelligibility, ducking attack/release, SFX placement and headroom at playback speed.

Run `./art describe mixpreview --full` for fields, defaults, outputs and requirements.
