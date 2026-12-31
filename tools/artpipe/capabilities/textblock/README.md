# textblock

Find every text area with its readable string, box, tight letter mask and measurable coarse kind, or remove masked letters into a clean picture and a transparent text layer.

Read when: locating and reading text in an image, or removing lettering into a clean image and transparent text layer. Start with the [text recognition guide](../../../../docs/artpipe/kinds/textblock.md).

## Modes and engines

- **`mode: "find"` (default):** writes `text.json`, full-canvas `mask.png`, per-region `masks/text_NNN.png` and `preview.png`. Zero regions is valid (`count: 0`, black `mask.png`).
- **`mode: "remove"`:** also writes `clean.png` and straight-alpha `text_layer.png`, keeping pixels outside `mask.png` and source alpha byte-identical. Locally flat grounds use deterministic CPU nearest fill; textured grounds default to `fill: "lama"` (LaMa ONNX on CPU via `./art install --component lama-onnx`), or use `fill: "cpu"` (`layer_fill`) or a repaint engine (`sdxl`, `klein`, `anime`, `zimage`, `qwenedit`).
- **Readers:** `ppocr_v5` (default, CPU, Apache-2.0) reads Latin, Chinese, Japanese, Korean, Cyrillic and Arabic; `ppocr` (CPU, Apache-2.0) reads unaccented Latin and Chinese; `florence2` (MIT) reads stylised Latin only; `qwen3_vl` (Apache-2.0) reads detected crops. Set `script` to fail at plan time if an engine cannot read it.
- **Unrecognized marks:** pass tight pixel boxes in `mark_boxes` (`[[left, top, right, bottom]]`) under `mode: "remove"` to mask contrasting strokes without OCR; a box with no contrasting strokes warns and removes nothing.

```sh
./art plan '{"goal":"textblock","input":"input/sign.png","mode":"find"}' --save read-sign
./art doctor --job read-sign
```

## Review

Check preview.png and mask.png for tight letter strokes (counters open, outlines included, zero false hits on textures), and in remove mode verify clean.png has seamless fill with zero outside-mask pixel changes and text_layer.png holds clean straight-alpha letters.

Run `./art describe textblock --full` for fields, defaults, outputs and requirements.

## Known issues

- Its bench fails: find 61 of 65, remove 54 of 65 on the CPU and 49 of 65 with sdxl.
- ppocr reads Latin and Chinese characters. Kana, Hangul, Arabic and Cyrillic are found and masked, with text null.
- Small faint watermarks on busy texture can be missed, and detached dots of Arabic letters can stay behind.
- Fills behind wide letters on detailed scenery are guesses; review clean.png.
