# loraprep

Prepare approved images and local captions for LoRA training.

Read when: preparing approved images, rights records and captions into an ImageFolder dataset (`dataset.json`, `samples/`, `rights.json`) for `loratrain`. No training runs in this step.

## Rights and dataset options

Supply `images` and one aligned `rights` record per image (`approved: true`, `license`, `consent` and optional source `sha256`). Replace placeholder text with actual evidence; the step checks declared fields only. `base` defaults to `klein-base-4b` (set `loratrain.model` separately to select training weights).

```sh
./art plan '{"goal":"loraprep","images":["$image"],"rights":[{"approved":true,"license":"Your approved source license","consent":"Your consent record"}],"base":"klein-base-4b","buckets":[[1024,1024]],"seed":17}' --inputs '{"image":"input/sample.png"}' --save prep-lora
```

Images undergo orientation correction (EXIF) and red-green-blue `matte` compositing, then crop to the closest `buckets` aspect ratio (use one bucket size when feeding `loratrain`). Exact duplicate crops are dropped before seeded `holdout`; optional `duplicate_mae` checks 32x32 thumbnails and can merge unrelated textures.

Supply `captions` (one nonempty string per image) to skip local SmolVLM captioning; otherwise inspect all generated `.txt` captions and `metadata.jsonl` before training.

## Review

Verify permission evidence, crop, caption accuracy and holdout independence.

Run `./art describe loraprep --full` for fields, defaults, outputs and requirements.

## Known issues

- The local captioner can misstate or omit secondary colours; review generated captions before training.
