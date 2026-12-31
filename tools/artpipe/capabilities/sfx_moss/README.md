# sfx_moss

Synthesize mono sound effects and ambience with MOSS-SoundEffect v2.

Read when: generating 48 kHz mono sound effects or ambience under Apache-2.0 with MOSS-SoundEffect v2 (`engine: "moss"` on `sfx`, `foley` or `ambienceloop`; omitting it keeps Stable Audio 3).

## Setup, limits and usage

Install weights (11.23 GB, safetensors only) with `./art install sfx_moss`, or see `workflows/artpipe/sfx_moss.json`. Requires ~12 GiB free video memory on `cuda` (`device: "cpu"` is practical only for tiny smoke tests):

```sh
./art plan '{"goal":"foley","engine":"moss","prompt":"Pebbles tumbling into a hollow wooden box","seconds":2,"seed":17}' --save moss-sfx
./art doctor --job moss-sfx
```

Maximum duration is 30 s including loop overlap: longest `ambienceloop` is 14.96 s (at default 80 ms crossfade) and direct `sfx_moss` with `loop: true` reaches 29.92 s. One-shots accept `trim_start` or `trim_db` (mutually exclusive and rejected with `loop: true`). Use `variants` for multiple seeds and inspect `moss.log` for timing and memory.

## Review

Listen for prompt match, cutoff, repetition and audible loop seams.

Run `./art describe sfx_moss --full` for fields, defaults, outputs and requirements.

## Known issues

- Output is 48 kHz mono up to 30 s including loop overlap (longest ambienceloop is 14.96 s at default 80 ms crossfade; direct sfx_moss loop up to 29.92 s); requires a 16 GB card (~10.1 GiB peak allocated VRAM with stage offload) because 100-step CPU inference exceeds 20 minutes per clip.
