# soundpick

Choose the ambience take that fits its words and has no crackle, hum, voices or traffic.

Give it finished loops, not raw takes: cutting and filtering change what is heard.
Takes are compared with the prompt and with seven faults through LAION CLAP, on the CPU by default. The best take without a fault is copied to take.wav. soundpick.json holds every score.
For rain or streams, name `water` and `static` in `allow`. If a take fails for crackle, listen first. Add `crackle` only for wanted drops of rain or a popping fire. This disables both the burst and crackle checks and can hide damage.
If no take is good enough, the step fails and says what each take sounds like. The finished steps stay usable. `./art recover MANIFEST --again STEP --seed N --save retry1` renders new takes.
Made for night, forest and rain. For wind and room tone use airnoise.
Install the model with `./art install --component clap-general`.

## Example brief

```json
{"goal": "soundpick", "takes": ["$one", "$two"], "prompt": "Steady soft rain on leaves", "allow": ["water", "static"]}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe soundpick --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `takes` | list of `audio` | Required |  |
| `prompt` | `str` | Required | Nonempty text the takes were made from. Everything after a "no", "not" or "without" is ignored. |
| `allow` | `list` | `[]` | Sounds that belong to the scene and are no fault: crackle, traffic, water, voice, hum, static, knock. |
| `max_fault` | `num` | `1.05` | Highest accepted likeness to a fault, in spreads above an average generated take. |
| `max_burst` | `num` · at least 1 | `2.2` | Highest accepted peakiness at 6 to 9 kHz within any 2 seconds. Steady noise is about 1.2, a snap or crackle 2.5 and more. |
| `device` | `str` · `"cpu"`, `"cuda"` | `"cpu"` |  |
| `max_voice` | `num` | `0.45` | The same as max_fault for voices, in the most voice-like 10 seconds. |
| `second_engine` | `str` · `"none"`, `"moss"` | `"none"` | When no take is good, render up to as many takes with MOSS and keep the first good one. Needs ./art install sfx_moss and about 12 GB of GPU memory. |

## Outputs

Primary file `take.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `take.wav` | `audio` | Yes |
| `soundpick.json` | `metadata` | No |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `torch`, `transformers` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2000 | 10 | 30 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models clap-general

## Review

Listen to the chosen take. The limits come from 21 loops heard by one listener.

Use `./art describe soundpick --full` for integrity overrides.

## Known issues

- Can mistake rain for crackle unless water/static are listed in allow, and can occasionally reject usable MOSS takes.
