---
audience: caller
covers: [tools/artpipe/capabilities/textblock/, tools/artpipe/textblock*.py]
verified: 7752c897f
---
# Plan text recognition
Read when: reading or removing text in an image

Supply `input` with `mode: find` to return recognized strings, boxes and tight letter masks. Run `./art route textblock` for script support and machine fit.

- `ppocr_v5` (default, CPU) reads Latin with accents, Chinese, Japanese, Korean, Cyrillic and Arabic, including two scripts on one sign, as well as rotated or drawn Latin lettering. It leaves Greek, Hebrew, Thai and Indic unread with a warning; all-caps look-alikes (МОСКВА, ΝΟΤΑ) read as Latin. Set `script` when known so an engine that cannot read it fails at plan time. Check word counts against the image.
- `ppocr` (CPU) reads unaccented Latin and Chinese only; other scripts can return Latin look-alikes.
- `florence2` helps on stylised or rotated Latin lettering, but invents wrong letters on other scripts without warning.
- `qwen3_vl` reads only regions located by the text detector; inspect masks first and run `./art doctor` to check device fit.

`mode: remove` also writes a clean image and transparent text layer. Zero detected text is valid. Flat grounds fill deterministically on CPU; elsewhere `fill: lama` (default) continues lines and shapes, while `fill: cpu` is faster and often matches grass, gravel and fur more closely. Wide text over textured scenes can leave fragments or patches.

For signatures or scribbles missed by `find`, run `mode: remove` with `mark_boxes: [[left, top, right, bottom]]` in pixels to mask contrasting pen strokes inside each box; inspect edges yourself for leftover strokes or visible fill.

See the [textblock contract](../../../tools/artpipe/capabilities/textblock/README.md) and `./art describe textblock --full` for fill options and outputs.
