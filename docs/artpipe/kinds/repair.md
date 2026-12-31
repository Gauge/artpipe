---
audience: caller
covers: [tools/artpipe/repaint.py, tools/artpipe/refine.py]
verified: 48000f9b4
---
# repair: fill, extend or rework an area
Read when: using repair, inpaint, outpaint or img2img

Fields: `./art describe repair`.

A single masked repair or outpaint runs the same recipe as [repaint](../../../tools/artpipe/capabilities/repaint/README.md), which is the simpler step for filling an area or extending a picture. Use `repair` for `img2img`, chained grain matching and tiles.

- `mode: inpaint` takes a matching grayscale `mask`: white edits, black keeps, grey feathers.
- No mask? Use the `repaint` goal: `"element":"hat"` finds a named thing in the picture, `"box":[x0,y0,x1,y1]` marks a
  rectangle, for example `./art plan '{"goal":"repaint","input":"PICTURE","element":"hat","method":"fill","prompt":"a red cap"}'`.
  `segment` writes masks for several named things.
- `mode: outpaint` takes `pad` `[left, top, right, bottom]`.
- Extending flat or pixel art can soften colours or break the pixel grid.
- `mode: img2img` generates the whole picture anew. For another medium, light or colour use [edit](edit.md)
  instead: see [the strength of img2img](#the-strength-of-img2img).
- `inpaint`, `outpaint` and `img2img` as kinds set the mode. See [method selection](#name-the-method) for masked repairs.

## Name the method

Set `method` on `inpaint`, `repair` and `repaint` to choose what happens inside a selection.
A named native engine or paint-only controls can imply `paint`. When the operation is still open, plan returns
`choose_method` with the choices below. The prompt describes the result and does not choose the operation.
For masked SDXL fill, the source checkpoint and LoRAs generate from surrounding colours with a differential noise mask.
On `repaint`, supply an optional source-sized `fill_draft` to start from a draft you have inspected, and set `strength`
to control how much the source model changes it. Inspect the result and the join evidence in `paste.json`.

Without an `engine`, `paint`, `fill`, extensions and `img2img` run on the model that made the picture, with its LoRAs, sampler,
`cfg` and, when you send none, its prompt. The recipe comes from the run that made the picture or from the settings in the file.
`denoise` stays the step's own. If the source model is unknown, an explicit `method: fill` can use Klein. Other operations may ask for a model and settings. Read the plan before running.

| `method` | For | Runs on |
|---|---|---|
| `paint` | small changes to what is there, creases and scratches; the old picture can show through | the picture's model or `engine` |
| `fill` | something new in place of the old, or an empty background: "a blue bowl of lemons" | the picture's model; by name `klein` |
| `mend` | a stain, patch or cluster of scratches: "Remove the stain from the coat" | `klein` |
| `surface` | a new material on a thing that keeps its shape: "made of granite" | `klein` |
| `reshape` | another thing or outline: "Turn the hat into a hood" | `klein` |

For taking a thing out and painting what it hid, see [removal](../REMOVALS.md).

A named selection can cover the background showing through a wheel, chair, handle or fence. See `mask.png`.
To keep those openings intact, add `protect`, a grayscale PNG the size of the source. Paint white over the background
to keep. Keep highlights and patterns on the subject black in `protect` so those areas can still be repainted.

For Klein, plan shows added sentences in `added_words` and colour-dependent variants in `prompt_additions`.
Use `"added_words":false` to omit them. Only `paint` accepts `denoise` or `cfg`.

`reshape` also paints outside the old outline, and `warnings` says so. The rest of the picture keeps every pixel. A thing
that only gets longer or wider is asked for in its own colour; name a colour to change it. It can add an extra piece: try another seed. It needs an opaque picture; a cutout stays inside its outline.

`fill` blanks the mask. Include the old object, unwanted shadows and room for its replacement. Outside pixels stay
unchanged. In `paste.json`, `fill.hole_colour_share` estimates surviving guide tint, and `flat_ground` records matched
colours. If the hole remains, name the material to generate. For colour shifts try `keep_backdrop` with `crop_context`.

Everything under the mask is redrawn, people included. The plan flags masks over a quarter of the image.

For `mend`, mask the whole flaw. `flaw_check` in `paste.json` compares the patch with the picture beside it, and `warnings`
says when all or part of the flaw stayed (`kept_box` shows where), something new took its place or the patch came out smooth. It allows colours that
stay in place and continue into an unchanged area beyond the mask. A flaw in a colour the picture has
beside it can escape the check. For a blank hole use `fill`.

For mend, Klein crop edits fill thin marks from both sides. If plan confirms this, no prompt goes to a model and no weights are needed.
See `mend` in `paste.json`.
Cover the whole mark. Warnings say how many pixels it extends past the mask.

For new texture use `method=paint`, `engine=sdxl`. Describe the texture. Naming scratches can produce them.
For “Paint a gold seam along the crack”, Klein sees the mark as a guide. The seam followed the line on a bridge
and a cup, darkening at one end on the cup. Only the masked line is pasted, so wider details can clip.

## The strength of img2img

Use `img2img` for a redraw based on the source, with optional LoRAs or `input_tint`. A low `denoise` can leave most of the original texture or colour intact. Raising it gives the model more room to redraw. Compare faces, details and layout when you change it. For an instruction about style or lighting, try [edit](edit.md).

## Extending a picture

`"pad":[128,0,128,0]` adds pixels left, top, right and bottom. Without an `engine`, extending uses the source picture's own checkpoint, LoRAs, sampler, `cfg` and prompt when known.

The default overlap aims for 20% of the source axis, capped at 256 px and limited to keep a protected core. The overlap can change; the core stays byte-identical in RGBA. A white `protect` mask also preserves marked pixels in a `repaint` extension. `prefill: "blur"` continues broad colours and `prefill: "pattern"` tries repeating edges. `seam_cut: true` uses a quiet path through sufficient overlap. `two_pass: true` adds a detail pass per padded side after a downscaled first pass on supported native engines. Read the actual pass count in `paste.json`.

- **`"overlap": 0`:** keeps every old pixel untouched, at higher risk of a join line, tone step or broken plank/cloud.
- **`"method": "fill"`:** what a Klein picture gets when you name no method. It blanks a pale paper border when `overlap` is set. A blurred margin can show in the new area.
- **Klein without that blur:** `repaint` with `"method": "paint"`, `"latent_mask": true`, `"source_reference": false` and `prefill` `"blur"` or `"pattern"`. This option can still leave a visible join. Compare each result with the source.
- **`"seam_cut": false`:** straight inward smoothstep feather over `overlap`.

Describe the whole picture. `extend_check` in `paste.json` points out possible join defects. An intentional repeated pattern can trigger a warning. Use `"variants": 3` for separate takes, inspect each at 100%, and choose the take yourself.

## Grain

Add `"grain_patches":[[16,32,48,48],[180,30,32,64]]` to `repair` with `mode=inpaint` or [guidedvideo](../../../tools/artpipe/capabilities/guidedvideo/README.md). Choose opaque, flat patches with the texture you want. Rectangles are `[x,y,width,height]` in output pixels, at least 16×16. Samples come from the source after resizing or the first guide after center cropping. Omit the option to skip matching.

The matcher estimates luminance power across three spatial frequency bands using detrended 16×16 windows. It adds only missing power, weighted by the final edit mask after compositing and any tile assembly. Samples at or below half an 8-bit level of total RMS add nothing. This cannot repair color shifts or patterns.

For video set `"grain_correlation":0.6` for partial persistence between frames. Zero (default) draws fresh noise. One holds the field at fixed screen coordinates. The first editable frame sets the amount for the shot. Locked keys stay intact.

Inspect `grain.json` beside each result. Band edges are cycles per pixel. Each frame reports added RMS and compares band RMS on opposite sides of the 50% mask contour in 8-bit levels. Before and after use the same pre-grain exterior reference. Missing windows give null comparisons. Check motion at delivery speed.

For large pictures see [tiles](upscale.md#tiles-exact-sizes-and-protected-areas).
