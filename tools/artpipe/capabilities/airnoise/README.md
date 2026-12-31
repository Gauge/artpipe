# airnoise

Make wind or quiet room tone from filtered noise that loops exactly.

Use it instead of a sound model for wind and room tone: in blind listening the models' wind and room takes held surf, voices, knocks and screeches.
The last sample runs into the first, so it needs no audioloop step. Each seed gives other gusts.
The room tone is very quiet noise that no listener has reliably judged: the same listener also heard air in a silent file. Plain silence is the alternative.
Keep a room tone quiet: raised to the level of a wind it is heard as an airplane cabin. mixpreview leaves its level alone on the music bus. The ambience step raises quiet beds, so do not send a room tone through it.

## Example brief

```json
{"goal": "airnoise", "sound": "wind", "seconds": 24}
```

## Options

See `./art describe airnoise --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `sound` | `str` · `"wind"`, `"room"` | Required |  |
| `seconds` | `num` · 4 to 180 | `24` |  |
| `rate` | `int` · 32000 to 96000 | `48000` |  |
| `target_lufs` | `num` · -65 to -14 | `null` | Loudness. Default -26 for wind and -48 for room. |

## Outputs

Primary file `loop.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `loop.wav` | `audio` | Yes |
| `audio.json` | `metadata` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1000 | 10 | 5 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Listen at the level of the finished mix, beside silence for a room tone.

Use `./art describe airnoise --full` for integrity overrides.

## Known issues

- Room tone can occasionally read as having a faint hum depending on seed; audition before use.
