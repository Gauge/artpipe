# soundpick

Choose the ambience take that fits its words and has no crackle, hum, voices or traffic.

Read when: selecting the cleanest finished ambience loop (`take.wav`, `soundpick.json`) from several candidates for night, forest or rain beds (for wind and room tone use `airnoise`).

## Setup and usage

Install LAION CLAP with `./art install --component clap-general`. Pass finished loops (not raw takes) in `takes` and the generation `prompt` (text after `no`, `not` or `without` is ignored):

```sh
./art plan '{"goal":"soundpick","takes":["$one","$two"],"prompt":"Steady soft rain on leaves","allow":["water","static"],"seed":17}' --inputs '{"one":"output/a/loop.wav","two":"output/b/loop.wav"}' --save pick-rain
```

Runs on the processor by default (`device: "cpu"`), screening seven faults (`crackle`, `traffic`, `water`, `voice`, `hum`, `static`, `knock`) plus high-frequency bursts (`max_burst`). Name wanted scene sounds in `allow` (e.g. `water`, `static` for rain); add `crackle` only after listening because it disables both crackle and burst checks.

If all takes fail, the step reports what each sounds like while preserving finished upstream takes; retry with `./art recover MANIFEST --again STEP --seed N --save retry1`, or set `second_engine: "moss"` (requires `./art install sfx_moss` and ~12 GB video memory).

## Review

Listen to the chosen take. The limits come from 21 loops heard by one listener.

Run `./art describe soundpick --full` for fields, defaults, outputs and requirements.

## Known issues

- Can mistake rain for crackle unless water/static are listed in allow, and can occasionally reject usable MOSS takes.
