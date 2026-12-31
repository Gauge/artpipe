# pixelicon

Produce 32×32 RGBA icons from an image or text.

Supply input for pixelize or a prompt with engine=nyx. Pixelize uses source transparency or removes a flat border backdrop before reducing the icon. For a textured or uneven background, run `cutout` first and pass the transparent image to pixelicon. Name one object and its colours; the block opens the prompt with "pixel art icon of", without which Nyx generates noise.
Nyx uses the publisher ONNX graph, local SigLIP, Heun integration and binary alpha. See nyx.lock.json for files.
No locked palette for Nyx. Training data provenance and output rights need separate review.

## Example brief

```json
{"goal": "pixelicon", "engine": "nyx", "prompt": "pixel art icon of a ceramic teapot"}
```

## Options

See `./art describe pixelicon --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Optional |  |
| `engine` | `str` · `"pixelize"`, `"nyx"` | `"pixelize"` | Nyx ONNX 147 MB with SigLIP 813 MB, Apache-2.0. CPU, 0 VRAM, 2.8–3.5 s per warm icon at 30 iterations. |
| `prompt` | `str` | `null` |  |
| `prompt_prefix` | `str` | `"pixel art icon of "` | Prefix added for Nyx prompts; set empty string to pass the prompt verbatim. |
| `iterations` | `int` · at least 1 | `30` |  |
| `cfg` | `num` · at least 0 | `4` |  |

## Outputs

Primary file `pixel.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `pixel.png` | `image` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 6144 | 2 | 4 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Inspect at 1x for recognizable shape, missing details, duplicates and opaque background.

Use `./art describe pixelicon --full` for integrity overrides.
