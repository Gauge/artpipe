# loratrain

Train a LoRA on a prepared dataset with the shared ComfyUI.

Read when: training a Klein 4B low-rank adapter (LoRA) from a prepared `loraprep` dataset (`dataset.json`) using ComfyUI's built-in trainer.

## Training and weights

Every image in the dataset's train split must share one pixel size (set uniform `buckets` in `loraprep`). `model` defaults to undistilled `klein-base-4b`; set `loratrain.model` explicitly to choose `klein`, `klein-base-4b` or `klein-base-4b-bf16` (`loraprep.base` alone does not select training weights).

```sh
./art plan '{"goal":"loratrain","dataset":"$dataset","model":"klein-base-4b","steps":1000,"rank":8,"seed":17}' --inputs '{"dataset":"output/prep/dataset.json"}' --save train-lora
./art doctor --job train-lora
```

`megapixels` defaults to `0.5` (1 megapixel without `offloading: true` exceeds 16 gigabytes of video memory). Optional `trigger` prepends text to every caption (no leading or trailing spaces). Reference latents are unsupported. ComfyUI requires a writable LoRA folder; a server with a fixed view of model folders may need a restart to load the saved file.

## Using the trained adapter

Generate on matching weights with `engine: "klein"`, `model: "klein-base-4b"` and `loras: [{"file":"@train/lora.safetensors","weight":1.0}]` (replacing `train` with your step identifier). `train.json` and file metadata record the base, dataset digest, settings and duration.

## Review

Compare generations with and without the LoRA at the same seeds. Check that it turns or poses the subject instead of copying a training image, that identity holds at the training views, and that prompts without the subject stay as they were.

Run `./art describe loratrain --full` for fields, defaults, outputs and requirements.
