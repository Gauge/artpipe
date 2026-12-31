# repaint

Generate anew inside a mask, box or named element, or extend past the edges with pad, keeping all unmasked pixels and source alpha byte-identical. Bench: FAIL on SDXL by one check (extend_seam), FAIL on Klein.

Named selections can include background through openings such as gaps between spokes. The plan lists this under selection_notes. Review mask.png, then use a source-sized grayscale protect PNG to mark background pixels in white. Leave highlights and patterns black so they can be repainted.
Supply input, prompt, and exactly one selection mode: mask (grayscale image), box ([x0, y0, x1, y1] pixels), element (named part segmented via SAM 3, or 'foreground'), or pad ([left, top, right, bottom] pixels to extend the canvas). Use selected repaint for textures and small faults. For whole-object changes, see the edit guide. Everything under the mask is generated anew, people included; use protect to keep parts inside a wide mask unchanged.
Inpaint crops around the selection with context (default 0.5 of the larger side), scales to work_pixels (default 1048576 on a 16 px grid), generates on the chosen engine, scales back, applies optional keep_backdrop, match_edge, intended_colours and grain_patches, feather-pastes, and measures paste_check into paste.json.
method names how a masked area is done. If the engine and other fields leave it open, plan asks for it. Use paint to paint over the old picture, fill for something new in place of the old (keeping the source model when known, else Klein), mend for a flaw, surface for a new material and reshape for another thing or outline. For removal, use edit with operation remove, keep_unchanged true and remove_target, element or box for the target.
Masked SDXL fill keeps the source checkpoint, LoRAs and sampling, prefills the mask from surrounding pixels and uses a differential noise mask. Use strength to control how far the fill can change. A source-sized fill_draft, such as a Klein take you inspected, can supply the initial image inside the mask. The join is recorded in paste.json. Pixels outside the selection keep their source bytes.
Another shape needs room outside the selection: method reshape with element 'hat' and 'Turn the hat into a hood', 'Change the short sleeves to long sleeves', or only what it becomes ('A grey wool hood'). Klein then generates the picture around it anew, and only the selected thing and the area where the new one came out are pasted; every other pixel stays. paste.json reshape and warnings say which way was taken and how much lies outside the selection. Name a colour to change it, otherwise a thing that only gets longer or wider is asked for in its own colour (paste.json reshape.prompt). Look for extra pieces beside the new shape and try another seed if there are any. A cutout stays inside its outline: reshape an opaque picture and cut out afterwards.
Extend uses a wide inward overlap (usually 20% of the padded source axis, capped at 256 pixels), a differential mask on native engines, overlap tone correction and a quiet-path seam cut with two-band blending (`seam_cut: true`), preserving all pixels outside the overlap byte-for-byte. Set `overlap: 0` to keep every source pixel untouched at a higher risk of a straight join line; set `two_pass: true` on native extensions for a detail pass when the first pass runs at reduced size. `extend_check` in paste.json measures both tone steps and structure breaks across the edge and emits a plain warning when a line may show. Extending flat or pixel art can soften colours or break the pixel grid. A pale paper border can remain as a frame. Crop it first, or use method fill with an explicit overlap covering the border plus the feather width.
Without an engine the model that made the picture paints, with its LoRAs, sampler, cfg and prompt; plan says so under picked. Name an engine to use another; hardware never changes the choice. Unsupported engine+input cells fail during planning with structured facts and alternatives from workflows/artpipe/engines.json.
Defaults (unset options only, recorded in inputs.json "defaults"): sdxl and anime inpaint use a noise mask with differential 32 at strength 1.0; klein uses latent_mask with differential 32 and no source reference latent (extend also prefills with reflect), and other engines extend with reflect prefill. Optional sdxl helpers are never enabled automatically; installed ones are named in the plan so you can opt in with `inpaint_model` (`sdxl-inpaint-01/diffusion_pytorch_model.fp16.safetensors`, replaces checkpoint and LoRAs) or `inpaint_controlnet` (`xinsir-union-promax`). Fetch them with `./art models --fetch https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1/resolve/115134f363124c53c7d878647567d04daf26e41e/unet/diffusion_pytorch_model.fp16.safetensors --as sdxl-inpaint-01` and `./art install --component xinsir-union-promax`.
Bench status: SDXL meets the pass-rate bars but FAILS because extend_seam fails 4 of 32 clean cases; Klein FAILS the within-seeds bar; anime, Z-Image and qwenedit are not benched. The DINOv3 restoration cosine is reported as a fact and does not decide (project decision, docs/artpipe/DECISIONS.md). Treat check_paste as evidence, not proof. Colours asked for in prompt are allowed in paste_check automatically while unasked colours stay flagged; list exact hex shades in intended_colours when needed. The seam check then allows a matching result along an existing outline. Check the result visually where the selection crosses the subject or changes its silhouette.

## Example brief

```json
{"goal": "repaint", "input": "$source", "mask": "$mask", "method": "fill", "prompt": "A blue ceramic cup on the wooden table."}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe repaint --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Source RGB or RGBA image to repaint or extend. |
| `mask` | `image` | Optional | Source-sized grayscale selection mask (white repaints, black preserves exact pixels). |
| `protect` | `image` | Optional | Source-sized grayscale mask. White preserves original pixels, including background seen through named-subject openings. Black leaves the selection as it was. |
| `fault_mask` | `image` | Optional | Optional source-sized grayscale mask of only the local fault inside box/mask; only fault_mask plus a small rim is pasted, while everything else in box is shown to the model and stays byte-identical. |
| `references` | list of `image` | Optional | Optional identity or style reference images (native on klein/qwenedit, IP-Adapter on sdxl). |
| `fill_draft` | `image` | Optional | Optional source-sized registered draft for masked SDXL fill. It starts the edit inside the selection. Choose strength to control how much the source checkpoint repaints. |
| `control` | `image` | Optional | Optional pose, depth, canny or gray guide image (native on sdxl/zimage, reference-emulated on klein/qwenedit). |
| `prompt` | `str` | Required | Instruction or description of the content to paint in the selected or extended area. |
| `box` | `list` | `null` | Pixel rectangle [x0, y0, x1, y1] to repaint when mask is omitted. |
| `fault_box` | `list` | `null` | Optional pixel rectangle [x0, y0, x1, y1] of only the local fault inside box/mask; only fault_box plus a small rim is pasted, while everything else in box is shown to the model and stays byte-identical. |
| `element` | `str` | `null` | Named part or subject segmented via SAM 3 (or 'foreground' via cutout) when mask and box are omitted. |
| `element_grow` | `int` · 0 to 64 | `4` | Dilation radius in pixels applied to segmented element masks. |
| `instances` | `int\|list\|object` | `null` | When element or mask holds several separate faces or hands (numbered 1..N left to right): omit to repair each in turn in its own crop, give 1 or [1, 2] to repair selected ones, or {"1": "words", "2": "words"} to give each its own prompt. |
| `outline_only` | `bool` | `false` | Search only: number every instance of element on one sheet (outline-preview.png), paint nothing, no model, prompt or denoise needed. The second call leaves out element/part and passes mask "@RUN:STEP/target.png" with instances (for example {"2": "words"}); it does not search again. |
| `hand_repair` | `bool\|object` | `false` | Run the masked hand repair loop across seeds (with a 21-point hand pose guide on sdxl, zimage, klein and qwenedit; seed retries and hand_check only on other engines). |
| `pad` | `list` | `null` | Extend canvas by [left, top, right, bottom] pixels (outpaint). |
| `alpha` | `str` · `"opaque"`, `"extend"` | `null` | With pad: extend continues a transparent layer's silhouette into the new area. Unset or opaque: the new area is opaque. Bench: PASS on SDXL; Klein not benched. |
| `cutout_engine` | `str` | `null` | Matte engine for extending an alpha layer or repeating a transparent layer. The result reports missing weights and use of colour keying. |
| `loop` | `str` · `"x"`, `"y"`, `"xy"` | `null` | With pad: make the result repeat along x, y or both. The pads of that axis are painted as one gap between the layer's end and its start; with zero pads, overlap pixels at each end are repainted. Bench: PASS on SDXL; Klein not benched. |
| `engine` | `str` · `"sdxl"`, `"klein"`, `"anime"`, `"zimage"`, `"qwenedit"`, `"flux1"`, `"krea2"`, `"chroma"`, `"sd15"` | `null` | Omit to keep the recorded source model and compatible settings. Masked fill on SDXL keeps the checkpoint and LoRAs. For removal, use edit with operation remove, keep_unchanged true and a target. Use method paint for native masked repainting over the existing pixels. If the model is unknown and the method leaves it open, plan asks. |
| `model` | `str` | `null` | Explicit model profile ID (for example sdxl, animagine, klein, anime, zimage, qwenedit). |
| `variant` | `str` | `null` | Explicit precision or quantization variant ID. Never auto-selected by VRAM. |
| `offload` | `object` | `null` | Explicit placement control {"method": ..., "flags"?: [...]} configured by the caller. |
| `weight_dtype` | `str` · `"default"`, `"fp8_e4m3fn"`, `"fp8_e4m3fn_fast"`, `"fp8_e5m2"` | `null` | Explicit denoiser weight cast where supported by the family. |
| `context` | `num` · 0 to 4 | `0.5` | Context margin around the selection box as a fraction (0..4) of its larger side. |
| `work_pixels` | `int` · 0 to 4194304 | `1048576` | Target sampling area in pixels on a 16 px grid (0 keeps crop size). |
| `feather` | `int` · 0 to 256 | `null` | Inward smoothstep feather width in pixels (default 6 on inpaint). On extend it stays inside overlap: up to 24 px, 0 without overlap. |
| `ramp` | `int` · 1 to 256 | `null` | Linear inward blend width in pixels (mutually exclusive with feather). |
| `overlap` | `int` · 0 to 512 | `null` | Pixels of inward overlap on padded sides during extend. By default uses 20% of the padded source axis, adjusted for small sources and capped at 256 pixels; 0 keeps every old pixel untouched at a higher risk of a join line. |
| `seam_cut` | `bool` | `null` | With pad and overlap: true blends along a minimum-cost seam path through quiet places with two-band tone/texture blending; false uses a straight inward feather. |
| `two_pass` | `bool` | `null` | With pad on native engines, add a native-resolution detail pass if the first pass is downscaled. |
| `prefill` | `str` · `"grey"`, `"edge"`, `"reflect"`, `"blur"`, `"pattern"` | `null` | Canvas extension prefill mode before generating ('blur' uses progressive continued blur with no coloured guide; 'pattern' continues level repeating edge periodicity). |
| `inpaint_latent` | `str` · `"vae_inpaint"`, `"noise_mask"` | `null` | Native inpaint latent: vae_inpaint greys the masked pixels before encoding (for inpainting checkpoints at full denoise); noise_mask keeps the pixels and denoises only under the mask. Unset: noise_mask. With differential 0 and strength >= 0.8, anime or an explicit grow takes vae_inpaint. |
| `differential` | `int` · 0 to 256 | `null` | Differential diffusion on sdxl/anime: the model's mask ramps from 0 at the selection edge to full strength this many source pixels inside, read as per-pixel denoise strength, so the new part continues the pixels at the edge. Uses the noise_mask latent. 0 or unset: off. |
| `latent_mask` | `bool` | `null` | klein only: generate in Klein's own latent under a noise mask (with the source as reference latent) instead of the emulated crop edit; combine with differential for a soft ramp. |
| `method` | `str` · `"paint"`, `"fill"`, `"mend"`, `"surface"`, `"reshape"` | `null` | How a masked area is done; required on masked edits when not implied by a non-Klein engine or paint-only option (prompt words never choose it). paint: the engine paints what the prompt describes inside the mask, over the old picture. fill: new content in place of what is there. SDXL starts from surrounding colours with a differential mask. Klein removes the old content before generating the new one. mend: a stain, tear or other flaw goes and what lies under it runs on. For removal, use edit with operation remove, keep_unchanged true and remove_target, element or box for the target. surface: a new material or colour on a thing that keeps its shape. reshape: another thing or outline, which may leave the mask (opaque pictures only). All non-paint methods (except known-source fill) run on klein and add their own sentences to the prompt; the plan shows them. |
| `added_words` | `bool` | `null` | false sends your prompt without the sentences the method adds. |
| `source_reference` | `bool` | `null` | klein latent_mask only: also attach the source as a reference latent (default true). Off, Klein cannot copy a prefill or erased area from the reference. |
| `inpaint_model` | `str` | `null` | Explicit SDXL inpainting denoiser file under models/diffusion_models (9-channel UNet, for example sdxl-inpaint-01/diffusion_pytorch_model.fp16.safetensors); replaces the checkpoint's UNet and conditions on the masked image. sdxl only. |
| `inpaint_controlnet` | `str` | `null` | Explicit xinsir-union ProMax controlnet profile ID used in repaint mode (control image: source with the selection black), with a noise-masked latent. sdxl only. |
| `inpaint_control_strength` | `num` · 0 to 2 | `null` | Strength of inpaint_controlnet (default 1.0). |
| `grow` | `int` · 0 to 64 | `8` | Latent inpaint mask dilation in pixels on native engines. |
| `strength` | `num` · 0 to 1 | `null` | Denoise strength (0..1) on native engines; partial strength is rejected on klein and qwenedit. |
| `keep_backdrop` | `int` · 1 to 64 | `null` | Undo flat-backdrop colour drift up to this RGB level delta inside the mask. |
| `match_edge` | `int` · 2 to 64 | `null` | Shift interior Lab median to match an exterior ring of this pixel width. |
| `intended_colours` | `list` | `null` | Hex #rrggbb colours allowed in the repainted area without counting as foreign colour. |
| `colour_mode` | `str` · `"check"`, `"lock"` | `"check"` | Allow intended_colours in paste_check ('check') or snap pixels via recolour ('lock'). |
| `reference_crops` | `list` | `null` | Per-reference crop directives ('full', 'same', [x0,y0,x1,y1] or {box\|mask\|element, scale, mirror, context}). |
| `grain_patches` | `list` | `null` | Approved opaque [x, y, width, height] sample boxes at least 16x16 used to match film or paper grain inside the mask. |
| `max_leak` | `num` · 0 to 1 | `null` | Maximum allowed unmasked crop change fraction before paste. |
| `check_paste` | `bool` | `false` | Fail the step when paste_check or extend_check exceeds limits. |
| `paste_limits` | `object` | `null` | Optional per-metric limit overrides for paste_check or extend_check. |
| `negative` | `str` | `null` | Negative prompt text (native on sdxl, anime, and un-distilled qwenedit; rejected on distilled klein/qwenedit and zimage). |
| `style` | `str` | `null` | Optional style descriptor appended to the prompt. |
| `cfg` | `num` · 0.1 to 30 | `null` | Classifier-free guidance scale where native. |
| `guidance` | `num` · 0.1 to 30 | `null` | Distilled guidance of flux1. Other engines refuse it. |
| `steps` | `int` · 1 to 200 | `null` | Explicit sampling steps override. |
| `sampler` | `str` | `null` | Explicit ComfyUI sampler name. |
| `scheduler` | `str` | `null` | Explicit ComfyUI scheduler name. |
| `distill` | `bool` | `null` | Toggle Lightning distillation LoRA on qwenedit. |
| `controlnet` | `str` | `null` | Explicit SDXL ControlNet profile ID (defaults to xinsir-union). |
| `control_type` | `str` · `"pose"`, `"depth"`, `"canny"`, `"gray"` | `null` | Guide channel type for SDXL ControlNet or Z-Image Fun ControlNet. |
| `control_strength` | `num` · 0 to 2 | `null` | Guide conditioning strength (0..2). |
| `weight` | `num` · 0.01 to 3 | `null` | IP-Adapter reference weight on sdxl. |
| `lora` | `str` | `null` | Optional LoRA filename or @step output. |
| `lora_weight` | `num` · -4 to 4 | `null` | LoRA model strength. |
| `loras` | `list` | `null` | Ordered LoRA stack [{"file": NAME, "weight": W}] (optional clip_weight), applied in order; use instead of lora and lora_weight. |
| `lora_clip_weight` | `num` · -4 to 4 | `null` | LoRA strength on the text encoder. |
| `checkpoint` | `str` | `null` | Weight file in place of the engine's own, of the same family. |
| `vae` | `str` | `null` | VAE filename in place of the checkpoint's own. |
| `clip_skip` | `int` · 1 to 24 | `null` | Text encoder layer to read, counted from the last. |
| `prediction` | `str` · `"eps"`, `"v_prediction"`, `"lcm"`, `"x0"` | `null` | What the checkpoint predicts, when its profile does not say. |
| `zsnr` | `bool` | `null` | Zero terminal SNR, with prediction. |
| `shift` | `num` · 0.01 to 100 | `null` | Sigma shift of the model. |
| `use_tuned_profile` | `bool` | `null` | false ignores the settings tuned on this machine. |

## Outputs

Primary file `retouched.png` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `retouched.png` | `image` | Yes |
| `mask.png` | `image` | No |
| `paste.json` | `json` | Yes |
| `inputs.json` | `json` | No |

## Checks

| Check | Requirement |
| --- | --- |
| `outside_unchanged` | Structural |
| `alpha_preserved` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |
| Nodes | `LoadImage`, `SaveImage`, `VAEDecode` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 8192 | 8192 | 16 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

Models sdxl, klein, anime, zimage, qwenedit, flux1, krea2, chroma, sd15

## Review

Verify seamless mask boundaries, matching style/lighting/grain, zero backdrop patches or detached islands in paste.json, and byte-identical unmasked pixels and alpha.

Use `./art describe repaint --full` for integrity overrides.

## Known issues

- alpha and loop pass their SDXL bench (50 of 52 cases on the first seed, 52 of 52 within four), but its checks miss visible faults. Look at every result.
- loop can mirror shapes beside the join, and line art can keep a thin pale line there.
- alpha=extend can paint a plain block instead of feet under a flat vector figure, turn foliage brownish purple, and leave faint specks above a strip.
