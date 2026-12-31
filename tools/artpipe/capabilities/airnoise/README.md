# airnoise

Make wind or quiet room tone from filtered noise that loops exactly.

Read when: generating clean, exact-looping wind or quiet room tone on the processor instead of a sound model (which can add surf, voices, knocks or screeches).

## Usage and mixing

Choose `sound: "wind"` (default −26 LUFS) or `"room"` (default −48 LUFS), `seconds` (4–180, default 24) and `rate` (default 48,000 Hz); each `seed` varies gusts:

```sh
./art plan '{"goal":"airnoise","sound":"wind","seconds":24,"seed":17}' --save wind-loop
```

The last sample wraps directly into the first, so no `audioloop` step is needed. Keep room tone quiet (raising it to wind level sounds like an airplane cabin); `mixpreview` leaves its level untouched on the music bus, whereas `ambience` boosts quiet beds, so do not pass room tone through `ambience`. Plain silence is an alternative to room tone.

## Review

Listen at the level of the finished mix, beside silence for a room tone.

Run `./art describe airnoise --full` for fields, defaults, outputs and requirements.

## Known issues

- Room tone can occasionally read as having a faint hum depending on seed; audition before use.
