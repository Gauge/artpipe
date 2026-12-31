# webimage

Encode raster images or sprite sheets to lossless WebP and optional AVIF via Pillow.

Read when: exporting lossless WebP, AVIF, cropped/padded derivatives or animated APNG/WebP/GIF files on CPU via Pillow.

## Usage

```sh
./art plan '{"goal":"webimage","input":"input/sheet.png","formats":["webp","avif"]}' --save web-sheet
./art doctor --job web-sheet
```

- **Standard export (`formats`):** lossless WebP (`lossless: true`, exact RGB under alpha) and/or AVIF (`avif_lossless: true` uses 4:4:4 Q100) into `image.webp` / `image.avif`.
- **Derivatives (`derivatives`):** named crops/pads with optional `protect` boxes (`[x, y, w, h]`), `matte` (required for `jpeg`), `format` (`png`/`jpeg`/`webp`) and `max_bytes` into `derivatives/<name>.<format>`.
- **Animation (`animation`):** takes >= 2 equal-size PNGs in a directory (`format`: `apng`/`webp`/`gif`, `durations_ms`, `alpha`, `color: "srgb"`, `loop: 0` infinite; GIF requires 10 ms multiples and binary alpha) into `animation.{png,webp,gif}`.
- `derivatives` and `animation` are mutually exclusive and replace `formats` (omit `formats` or leave `["webp"]`). `webimage.json` is not bundle-eligible.

## Review

Inspect alpha edges, fine pixel art and subtle gradients; use lossless WebP for pixel-exact delivery and verify AVIF chroma fidelity.

Run `./art describe webimage --full` for fields, defaults, outputs and requirements.

## Known issues

- Narrow derivative crops can clip distant protected boxes; check clipped box indices in webimage.json.
