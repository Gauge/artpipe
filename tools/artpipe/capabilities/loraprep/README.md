# loraprep

Prepare approved images and local captions for LoRA training.

Supply approved images and aligned rights records. The default base is undistilled klein-base-4b, matching loratrain.model. To change weights set loratrain.model separately. Replace example rights with actual evidence. The step checks declarations only. EXIF orientation and matte precede a crop to the closest aspect ratio. Exact duplicate crops are dropped before seeded holdout. Optional thumbnail MAE may merge unrelated textures. Each split contains PNG and TXT pairs plus ImageFolder metadata.jsonl. Supplied captions replace SmolVLM captions. Review captions before training. No training runs here.

## Example brief

```json
{"goal": "loraprep", "images": ["$image"], "rights": [{"approved": true, "license": "Your approved source license", "consent": "Your consent record"}], "base": "klein-base-4b"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe loraprep --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `images` | list of `image` | Required |  |
| `rights` | `list` | Required | One record per image with approved=true, license and consent. Optional sha256 pins the source. |
| `base` | `str` | `"klein-base-4b"` | Intended base model ID or revision, for example klein-base-4b for undistilled Klein. Set loratrain.model separately to select the training weights. |
| `buckets` | `list` | `null` | Nonempty list of positive integer [width,height] pairs, otherwise preserve original dimensions. |
| `anchor` | `list` | `[0.5, 0.5]` | Two fractions in [0,1] for crop position from top left. |
| `matte` | `list` | `[255, 255, 255]` | Three RGB byte integers (0..255). |
| `duplicate_mae` | `num` · 0 to 255 | `null` | Also match mean absolute difference on 32x32 RGB thumbnails, in byte units. |
| `holdout` | `int` · at least 0 | `0` | Must leave at least one unique training image. |
| `prompt` | `str` | `"Describe this image in one short sentence."` |  |
| `max_tokens` | `int` · at least 1 | `48` |  |
| `captions` | `list` | `null` | One nonempty caption string per image in order, used instead of the local captioner. |

## Outputs

Primary file `dataset.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `dataset.json` | `dataset` | Yes |
| `samples` | `directory` | Yes |
| `rights.json` | `rights` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `tokenizers`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 4096 | 4 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models smolvlm

## Review

Verify permission evidence, crop, caption accuracy and holdout independence.

Use `./art describe loraprep --full` for integrity overrides.

## Results

- 2/3 showcase examples marked `works` and 1 marked `limitation` on 2026-12-16 (`output/showcase/loraprep/showcase.json`).

## Known issues

- “The blue validation flower is captioned only as yellow, the color of its center.” (`output/showcase/loraprep/showcase.json`, `split`)
