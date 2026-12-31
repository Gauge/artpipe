# pixelicon

Produce 32×32 RGBA icons from an image or text.

Read when: creating a 32×32 RGBA pixel icon on CPU either from an image (`engine: "pixelize"`) or directly from text (`engine: "nyx"`).

## Usage

```sh
./art plan '{"goal":"pixelicon","engine":"nyx","prompt":"a ceramic teapot","seed":17}' --save teapot-icon
./art doctor --job teapot-icon
```

- **`engine: "pixelize"` (default):** shrinks `input` using existing alpha or removing a flat border backdrop; run `cutout` first on textured or uneven backgrounds.
- **`engine: "nyx"` (Apache-2.0 ONNX + SigLIP, CPU, 0 VRAM):** generates a binary-alpha `pixel.png` from `prompt` (prefixed automatically with `prompt_prefix` `"pixel art icon of "`, without which Nyx outputs noise; name one object and its colours). Nyx has no palette lock, and training-data provenance and output rights require your own review.

## Review

Inspect at 1x for recognizable shape, missing details, duplicates and opaque background.

Run `./art describe pixelicon --full` for fields, defaults, outputs and requirements.
