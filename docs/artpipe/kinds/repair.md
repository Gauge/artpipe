---
audience: caller
covers: [tools/artpipe/repaint.py, tools/artpipe/refine.py]
verified: 7752c897f
---
# repair: fill, extend or rework an area
Read when: using repair, inpaint, outpaint or img2img

Fields: `./art describe repair`.

Single masked repairs and extensions run the same recipe as [repaint](../../../tools/artpipe/capabilities/repaint/README.md), which is simpler for filling an area or extending a canvas. Use `repair` for `img2img`, chained grain matching or tiled work.

- `mode: inpaint` takes a source-sized grayscale `mask` (white edits, black preserves, grey feathers). Without a mask, use `repaint` with `"element": "hat"` or `"box": [x0, y0, x1, y1]`, for example `./art plan '{"goal":"repaint","input":"input/picture.png","element":"hat","method":"fill","prompt":"a red cap","seed":17}'`. Use `segment` for multiple named masks.
- `mode: outpaint` takes `pad: [left, top, right, bottom]`. Extending flat or pixel art can soften colours or break the pixel grid.
- `mode: img2img` redraws the whole picture; for style, lighting or colour instructions see [edit](edit.md) and [img2img strength](#the-strength-of-img2img).
- Kinds `inpaint`, `outpaint` and `img2img` set `mode` directly.

## Name the method

Set `method` on masked `inpaint`, `repair` and `repaint`. A non-Klein `engine` or a paint-only option implies `paint`; otherwise `./art plan` stops with `choose_method`. Prompt text never selects the method.

Without `engine`, `paint`, `fill`, extensions and `img2img` inherit the source picture's checkpoint, LoRAs, sampler, `cfg` and (when omitted) prompt from its run or file metadata; `denoise` stays the step's own. When the source model is unknown, explicit `method: fill` can run on Klein; other operations ask for a model and settings. Read the plan before running.

| `method` | For | Runs on |
|---|---|---|
| `paint` | small edits, creases, scratches; source pixels can show through | source model or `engine` |
| `fill` | new content or empty background ("a blue bowl of lemons") | source model; else `klein` |
| `mend` | stains, patches or scratches ("Remove the stain from the coat") | `klein` |
| `surface` | new material keeping shape ("made of granite") | `klein` |
| `reshape` | new object or outline ("Turn the hat into a hood") | `klein` |

For removing an object and painting behind it, see [removal](../REMOVALS.md).

- **Openings and large masks:** Named selections can include background through wheels, handles or fences. Check `mask.png` and add a source-sized grayscale `protect` PNG (white preserves background; keep subject highlights and patterns black). Everything under the mask is redrawn, people included; the plan flags masks covering 25% or more of the image.
- **Prompt additions and tuning:** For Klein methods, `./art plan` reports added sentences in `added_words` and colour variants in `prompt_additions`; set `"added_words": false` to omit them. `paint` and masked SDXL `fill` accept `denoise` or `strength` and native tuning such as `cfg`. Klein methods (`mend`, `surface`, `reshape` and Klein `fill`) reject paint-only fields (`denoise`, `strength`, `latent_mask`, `inpaint_*`, `control*`, `differential`, `source_reference`, `grow`, `hand_repair`); they accept model tuning (`steps`, `sampler`, `scheduler`, `cfg`, `negative`, LoRAs, `style`), except distilled Klein variants reject `negative` and `cfg` (`repaint` accepts `cfg: 1.0`).
- **`fill`:** Masked SDXL `fill` starts from surrounding colours with a differential noise mask; on `repaint`, an inspected source-sized `fill_draft` can seed the mask with `strength` controlling how much the source checkpoint changes it. Klein `fill` blanks the mask first, so cover the old object, unwanted shadows and replacement room. Check `paste.json` for `fill.hole_colour_share` and `flat_ground`; if the guide colour lingers, name the material, or try `keep_backdrop` with `crop_context` for colour shifts.
- **`reshape`:** Requires an opaque picture (cutouts stay inside their outline) and can paint outside the old outline (`warnings` notes this); all other pixels stay unchanged. Lengthened or widened objects keep their colour unless you name another. If an extra piece appears, try another seed.
- **`mend`:** Mask the whole flaw. `flaw_check` in `paste.json` compares the patch with neighbours (`kept_box` locates surviving flaws, and `warnings` flags leftover flaws, foreign replacements or over-smoothing; flaws matching nearby colours can slip past). For thin marks, Klein crop edits can fill from both sides on CPU without a model or weights when the plan confirms it (`mend` in `paste.json`; warnings report mark extent past the mask). For new texture, use `method: paint` with `engine: sdxl` and describe the texture (avoid naming scratches). Only the masked line is pasted, so wider details can clip.

## The strength of img2img

Use `img2img` to redraw from the source with optional LoRAs or `input_tint`. Low `denoise` keeps original colour and texture; higher values redraw more. Compare faces, details and layout across values, or use [edit](edit.md) for style and lighting instructions.

## Extending a picture

`"pad": [128, 0, 128, 0]` adds pixels left, top, right and bottom, inheriting the source model and settings when `engine` is omitted.

Default `overlap` targets 20% of the padded source axis, capped at 256 px while keeping a protected core byte-identical in RGBA. A white `protect` mask also preserves marked pixels in `repaint` extensions. Set `prefill` to `"blur"` (broad colours), `"pattern"` (repeating edges) or `"reflect"`. `seam_cut: true` blends along a quiet path; `seam_cut: false` uses a straight inward smoothstep feather over `overlap`. `two_pass: true` adds a detail pass per padded side after a downscaled pass on supported native engines (check pass count in `paste.json`).

- **`overlap: 0`:** leaves every source pixel untouched, with higher risk of a join line, tone step or broken geometry.
- **Klein default vs `method: fill`:** Without `method`, Klein extensions use `latent_mask: true`, `differential: 32`, `source_reference: false` and `prefill: "reflect"` (or try `prefill` `"blur"` or `"pattern"`). Explicit `method: fill` runs a whole-canvas Klein edit and blanks a pale paper border when `overlap` covers the border plus `feather`, though a blurred margin can appear.

Describe the whole scene. `extend_check` in `paste.json` flags possible joins (intentional repeating patterns can trigger warnings). Use `"variants": 3`, inspect at 100% and pick the best take.

## Grain

Add `"grain_patches": [[16, 32, 48, 48], [180, 30, 32, 64]]` on `repair` (`mode: inpaint`), `repaint` or [guidedvideo](../../../tools/artpipe/capabilities/guidedvideo/README.md). Pick opaque, flat `[x, y, width, height]` rectangles at least 16×16 in output pixels (sampled after resizing or center cropping). Omit to skip matching.

The matcher measures luminance power across three spatial frequency bands with detrended 16×16 windows and adds only missing power weighted by the final edit mask (samples at or below 0.5 8-bit RMS add nothing; it cannot fix colour shifts or patterns). On video, set `grain_correlation` from `0` (fresh noise per frame, default) to `1` (fixed screen coordinates; e.g. `0.6` for partial persistence); the first editable frame sets the shot amount and locked keys stay unchanged.

Inspect `grain.json`: band edges are in cycles per pixel, with per-frame added RMS and before/after band RMS across the 50% mask contour in 8-bit levels (null when windows are missing). Check video motion at delivery speed.

For large pictures see [tiles](upscale.md#tiles-exact-sizes-and-protected-areas).
