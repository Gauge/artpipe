# textblock

Find every text area with its readable string, box, tight letter mask and measurable coarse kind, or remove masked letters into a clean picture and a transparent text layer.

Finds lettering in an image and can try to remove it.

In `find` mode, returns `text.json` (`artpipe.textblock/1`), full-canvas `mask.png`, per-region tight letter masks under `masks/text_NNN.png`, and `preview.png`. Each region reports `text` when readable above `min_text_confidence` (`null` otherwise), `confidence` (null from `florence2`, which gives no scores), `box` (`[x0, y0, x1, y1]` pixels), `box_norm`, `polygon`, `angle`, `curved`, `area_px`, and `kind` (`caption`, `sign`, `speech_bubble`, `watermark` or `logo` when pixel and geometric cues measure it unambiguously, else `null` with `kind_evidence`). Zero text regions is a normal result (`count: 0`, empty `regions`, black `mask.png`).

In `remove` mode, also writes `clean.png` and `text_layer.png` (straight-alpha RGBA). Locally flat backgrounds are filled deterministically on CPU via `layer_fill.fill_pixels(..., method='nearest')`. Textured backgrounds use `layer_fill.fill_pixels` when `fill='cpu'`, or `repaint.run_repaint` over the CPU prefill when `fill` names a generative engine (`sdxl`, `klein`, `anime`, `zimage`, `qwenedit`). Every pixel where `mask.png` is 0, and source alpha, stays byte-identical.

For a mark that `find` does not report, such as an invented signature, give its place in `mark_boxes`. The strokes inside each box are masked by their contrast with the ground, dark or light. A box in which no stroke stands out removes nothing, and a warning names it. Draw the box close to the mark: other strokes inside it that stand out as clearly go too.

Inspect the letters and surrounding texture after filling. Wide marks over a textured scene can leave fragments or a visible patch.

## Example brief

```json
{"goal": "textblock", "input": "$picture", "mode": "find"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe textblock --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Picture to inspect or clean (RGB or RGBA). |
| `mask` | `image` | Optional | Optional source-sized grayscale letter mask for remove mode; replaces OCR mask prediction when given. |
| `protect` | `image` | Optional | Optional source-sized grayscale protection mask subtracted from detected or supplied letter masks. |
| `mode` | `str` · `"find"`, `"remove"` | `"find"` | find reports and masks every text area; remove also fills the masked letters and extracts the transparent text layer. |
| `engine` | `str` · `"ppocr_v5"`, `"ppocr"`, `"florence2"`, `"qwen3_vl"` | `"ppocr_v5"` | Reader that locates and reads text. ppocr_v5 reads Latin, Chinese, Japanese, Korean, Cyrillic and Arabic; ppocr only Latin and Chinese. |
| `device` | `str` · `"cpu"`, `"cuda"` | `"cpu"` | Execution device for OCR engine (ppocr_v5 and ppocr use cpu; florence2 and qwen3_vl accept cpu or cuda). |
| `script` | `str` | `null` | Optional script of the letters: latin, chinese, japanese, korean, arabic or cyrillic. ppocr_v5 then uses only that reader. In find mode an engine refuses a script it cannot read, in plain words. |
| `min_confidence` | `num` · 0.05 to 1.0 | `0.5` | Minimum text-area detection confidence (0..1). florence2 gives no scores, so it ignores this. |
| `min_text_confidence` | `num` · 0.0 to 1.0 | `0.65` | Minimum recognition confidence (0..1) for ppocr_v5 and ppocr to report a readable string instead of null. |
| `fill` | `str` · `"lama"`, `"cpu"`, `"sdxl"`, `"klein"`, `"anime"`, `"zimage"`, `"qwenedit"` | `"lama"` | Fill for remove mode: lama (LaMa on the processor), cpu (layer_fill, no model) or a repaint engine. Locally flat grounds always take the exact CPU fill. |
| `fill_method` | `str` · `"auto"`, `"nearest"`, `"pushpull"`, `"telea"`, `"ns"` | `"auto"` | Method of layer_fill for fill cpu. Any other than auto needs fill cpu or a repaint engine. |
| `mask_grow` | `int` · 0 to 32 | `1` | Pixel dilation applied to tight letter masks before removal so anti-aliased fringes are replaced cleanly. |
| `mark_boxes` | `list` | `null` | Pixel boxes [left, top, right, bottom] around signatures or scribbles to remove in remove mode. Only the pen strokes inside each box are masked, and no OCR runs. |
| `prompt` | `str` | `null` | Optional repaint prompt override when remove mode uses a generative fill engine. |
| `negative` | `str` | `null` | Optional repaint negative prompt override when supported by the fill engine. |
| `recipe` | `object` | `null` | Optional generative fill conditioning (model, variant, cfg, steps, sampler, scheduler, loras, seed, prompt, negative). |

## Outputs

Primary file `text.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `text.json` | `json` | Yes |
| `mask.png` | `image` | Yes |
| `masks` | `directory` | Yes |
| `preview.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `outside_unchanged` | Structural |
| `alpha_preserved` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 16 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check preview.png and mask.png for tight letter strokes (counters open, outlines included, zero false hits on textures), and in remove mode verify clean.png has seamless fill with zero outside-mask pixel changes and text_layer.png holds clean straight-alpha letters.

Use `./art describe textblock --full` for integrity overrides.

## Known issues

- Its bench fails: find 61 of 65, remove 54 of 65 on the CPU and 49 of 65 with sdxl.
- ppocr reads Latin and Chinese characters. Kana, Hangul, Arabic and Cyrillic are found and masked, with text null.
- Small faint watermarks on busy texture can be missed, and detached dots of Arabic letters can stay behind.
- Fills behind wide letters on detailed scenery are guesses; review clean.png.
