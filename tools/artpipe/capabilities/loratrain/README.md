# loratrain

Train a LoRA on a prepared dataset with the shared ComfyUI.

Train a text-to-image LoRA from a loraprep dataset. Both loraprep.base and loratrain.model default to undistilled Klein 4B FP8 (klein-base-4b). To change the training weights, set loratrain.model. The dataset label alone does not select weights. The trainer puts the optional trigger before each caption. The seed fixes adapter initialisation and noise.

Generate on undistilled Klein with engine=klein, model=klein-base-4b and loras=[{"file":"@train/lora.safetensors","weight":1.0}] for a training step named train. Compare with the same prompt and seed without the adapter. Name loose parts and their positions in the prompt.

Compare images with and without the adapter at the same seed. Check the trait you trained and test it in different views and scenes.

ComfyUI’s built-in trainer uses bf16 compute, gradient checkpointing per denoiser block and forward hooks that leave quantized weights untouched. Reference latents are unsupported. The adapter metadata and train.json record the training base, dataset digest and settings. train.json also records training time. ComfyUI needs a writable LoRA folder. A server with a fixed view of its model folders may require a restart before it sees new files.

## Example brief

```json
{"goal": "loratrain", "dataset": "$dataset", "steps": 1000, "rank": 8}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe loratrain --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `dataset` | `dataset` | Required | dataset.json from loraprep. Every training image needs the same size. |
| `engine` | `str` · `"klein"` | `"klein"` | Klein 4B training family. Choose the weights with model. |
| `model` | `str` · `"klein"`, `"klein-base-4b"`, `"klein-base-4b-bf16"` | `"klein-base-4b"` | klein is the fast distilled FP8 model. klein-base-4b is undistilled FP8. klein-base-4b-bf16 requires the corresponding registered BF16 profile. Selection is explicit. |
| `steps` | `int` · 1 to 100000 | `1000` |  |
| `rank` | `int` · 1 to 128 | `8` |  |
| `learning_rate` | `num` · 1e-07 to 1 | `0.0003` | At 0.001 for 300 steps, two distilled Klein trials missed the basket and its lid. Try 300 to 1,000 steps and check the result against the same seed without a LoRA. |
| `batch_size` | `int` · 1 to 64 | `1` |  |
| `megapixels` | `num` · 0.05 to 4 | `0.5` | Training resolution. Images are scaled to this area. 1 megapixel without offloading ran out of memory on a 16 GB card. |
| `trigger` | `str` | `null` | Text placed before every caption, for example a rare token. Must not start or end with spaces. |
| `offloading` | `bool` | `false` | Stream weights from RAM during training for GPUs smaller than the model. |

## Outputs

Primary file `lora.safetensors` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `lora.safetensors` | `lora` | Yes |
| `train.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `safetensors` |
| Nodes | `TrainLoraNode`, `SaveLoRA`, `LatentBatch`, `ConditioningCombine`, `ImageScaleToTotalPixels`, `VAEEncode`, `SaveImage` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| Unknown | 16384 | 64 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

Models klein

## Review

Compare generations with and without the LoRA at the same seeds. Check that it turns or poses the subject instead of copying a training image, that identity holds at the training views, and that prompts without the subject stay as they were.

Use `./art describe loratrain --full` for integrity overrides.
