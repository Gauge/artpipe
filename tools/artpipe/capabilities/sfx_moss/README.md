# sfx_moss

Synthesize mono sound effects and ambience with MOSS-SoundEffect v2.

Set `engine` to `moss` on `sfx`, `foley` or `ambienceloop`. Omission keeps Stable Audio 3.
The separate worker generates 48 kHz mono PCM up to 30 s including any crossfade margin (safetensors DAC VAE only, no pickle weights). Longest loop: 14.96 s for `ambienceloop` (which renders 2x plus the default 80 ms crossfade within the 30 s cap) or 29.92 s for direct `sfx_moss` with `loop: true`. Use `variants` for multiple seeds.
The example uses 8 CPU steps for a smoke test. CUDA needs about 12 GiB free. Both paths use BF16.
Install with `./art install sfx_moss`. Inspect `moss.log` for timing and CUDA allocation. See `workflows/artpipe/sfx_moss.json`.

## Example brief

```json
{"goal": "sfx_moss", "prompt": "Pebbles tumbling into a hollow wooden box", "seconds": 2}
```

## Options

See `./art describe sfx_moss --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `engine` | `str` · `"moss"` | `"moss"` |  |
| `prompt` | `str` | Required |  |
| `seconds` | `num` · 0.05 to 30 | `3` |  |
| `loop` | `bool` | `false` |  |
| `trim_db` | `num` · -120 to -0.1 | `null` | One-shots only (cannot be combined with loop or trim_start): drop leading and trailing audio quieter than this many dB below the peak. |
| `trim_start` | `bool` | `false` | One-shots only (cannot be combined with loop or trim_db): cut leading silence while keeping a few ms before the onset. |
| `steps` | `int` · at least 1 | `100` |  |
| `cfg` | `num` · at least 0 | `4` |  |
| `sigma_shift` | `num` · at least 0.001 | `5` |  |
| `device` | `str` · `"cuda"`, `"cpu"` | `"cuda"` |  |

## Outputs

Primary file `sfx.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `sfx.wav` | `audio` | Yes |
| `audio.json` | `metadata` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `torch`, `transformers`, `einops`, `safetensors` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 12000 | 24000 | 10 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

Models moss

## Review

Listen for prompt match, cutoff, repetition and audible loop seams.

Use `./art describe sfx_moss --full` for integrity overrides.

## Results

- Four 3 s default CUDA takes on a 16 GB card (seeds 101-104: wood-box pebbles, iron bolt latch, cave water splash and pine campfire loop) ran in 25.4-34.0 s load+inference per clip at 10,117 MiB peak allocated VRAM alongside default Stable Audio 3 sfx (1.6-2.8 s ComfyUI render, 2,905-2,936 MiB clean VRAM).

## Known issues

- Output is 48 kHz mono up to 30 s including loop overlap (longest ambienceloop is 14.96 s at default 80 ms crossfade; direct sfx_moss loop up to 29.92 s); requires a 16 GB card (~10.1 GiB peak allocated VRAM with stage offload) because 100-step CPU inference exceeds 20 minutes per clip.
