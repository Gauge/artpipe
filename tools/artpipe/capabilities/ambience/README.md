# ambience

Schedule looping beds and scattered one-shots with evolving levels and stereo position.

Supply loop-ready beds and trimmed one-shots as PCM16 WAVs. Each layer selects zero-based clips. Set pan from -1 to 1 (default center).
A bed repeats one clip. Set interval_s [min,max] for shots starting at zero, with random start-to-start spacing and no immediate repeat across distinct indices.
Set envelope to increasing [seconds,linear gain] pairs for fades between weather or time states. End values hold. Omit for unity.
A clip with a peak below -20 dBFS and above 0.0001 full scale is raised, and `events.json` lists the gain. Raised clips below -40 dBFS also get a warning because their noise is raised too.
The mix and stereo stems share one attenuation if needed. The log lists sample positions, per-layer density, repeat distances and peaks before attenuation.
Plan with `./art plan workflows/artpipe/ambience.json --inputs '{"bed":"input/bed.wav","chime":"input/chime.wav"}'`.

## Example brief

```json
{"goal": "ambience", "samples": ["$bed", "$chime"], "seconds": 60, "layers": [{"clips": [0], "pan": -0.2, "envelope": [[0, 1], [30, 0.35], [60, 0.9]]}, {"clips": [1], "pan": 0.45, "interval_s": [4, 12], "envelope": [[0, 0.1], [35, 0.5], [60, 0.05]]}]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe ambience --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `samples` | list of `audio` | Required |  |
| `seconds` | `num` · at least 0.001 | Required |  |
| `rate` | `int` · at least 1 | `48000` |  |
| `highpass_hz` | `num` · 0 to 2000 | `80` | High-pass cutoff in Hz applied to looping outdoor/ambient beds to remove low rumble; set 0 to keep sub-bass. |
| `target_lufs` | `num` · -70 to 0 | `-26` | Target integrated loudness in LUFS for the ambience mix and shared stem gain (default -26 LUFS for background beds; set 0 to keep peak-capped unity gain). |
| `layers` | `list` | Required | Each layer takes clips, optional interval_s, pan and envelope. See guide. |

## Outputs

Primary file `mix.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `mix.wav` | `audio` | Yes |
| `events.json` | `events` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Listen across joins and transitions. Compare the stem sum with the mix. Watch for distracting repetitions.

Use `./art describe ambience --full` for integrity overrides.
