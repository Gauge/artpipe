# guidedvideo

Guide Wan with key images, a masked reference or an aligned PNG track.

The default engine is ti2v (Wan 2.2 5B). Choose vace or vace14 for Wan 2.1 VACE 1.3B or 14B, or a14b for Wan 2.2 I2V A14B. All share the pinned UMT5 encoder.
Ask for one clear action. For a camera move choose engine a14b: the default engine kept a forest path still when asked to glide along it. Without width and height, size picks the picture: full (default) for 16 GB, small for 8 GB. Use multiples of 32 and 4n+1 frames. All images are center cropped to fit. Supply at least one image or track.
A reference repeats across the shot. A track uses one naturally sorted PNG per frame, including any closing key.
TI2V holds the keys and generates the rest from full noise (denoise 1). A track or reference guides it only through what the noise leaves, so there denoise defaults to 0.8, and lower follows it more closely. Pose drawings can bleed through. With keys, a denoise below 1 nearly freezes the clip.
VACE uses native reference and control conditioning with strength (default 1). The vace14 loader casts the FP16 file to FP8 E4M3FN. Check weight terms with `./art licenses` or `./art models`.
A14B uses an opening image (first or reference), a closing image or both. Its mask applies only after decoding. It does not accept tracks, denoise or strength. Use at least two steps and default weight_dtype for the scaled FP8 expert pair.
First and last override guide endpoints. The keys condition sampling and are restored exactly after decoding.
A grayscale mask (supported on vace, vace14 and post-decode on a14b; rejected on default ti2v where latent masking produces coloured static — use videofill with mask_input for masked video repair or outpainting) allows changes in white and restores guide pixels in black. It applies to interiors between keys.
Loop closes on the opening key and omits the final sample. On ti2v, loop:true often leaves the subject nearly motionless; drop loop:true or use plain video when you need full movement. Inspect wrap.json for RGB mean absolute differences in 8-bit levels.
Use @id/frames or @id (frames.json) for playback.
Supply grain_patches such as [[8,12,48,32]] to match luminance grain from flat areas of the first fitted guide.
Set grain_correlation from 0 (fresh noise, default) to 1 (fixed screen coordinates). Locked keys stay unchanged.
The first editable frame sets the added power for the shot. Inspect grain.json for per-frame join differences in three bands.
Detail in the samples can look like noise. See docs/artpipe/VISUAL.md for coordinates, units and missing comparisons.

## Example brief

```json
{"goal": "guidedvideo", "first": "$image", "prompt": "The pennant waves in a breeze", "loop": true}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe guidedvideo --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `first` | `image` | Optional |  |
| `last` | `image` | Optional |  |
| `reference` | `image` | Optional |  |
| `mask` | `image` | Optional |  |
| `track` | `directory` | Optional |  |
| `prompt` | `str` | Required |  |
| `negative` | `str` | `null` |  |
| `size` | `str` · `"full"`, `"small"` | `"full"` | full is 1280 x 704 on ti2v and 832 x 480 on the other engines. small is 832 x 480 and 640 x 352, for 8 GB cards. |
| `width` | `int` · 32 to 16384 | `null` | Set together with height. Without them, size decides. |
| `height` | `int` · 32 to 16384 | `null` |  |
| `frames` | `int` · 5 to 16381 | `33` |  |
| `fps` | `num` · 1 to 1000 | `24` |  |
| `steps` | `int` · 1 to 10000 | `20` |  |
| `cfg` | `num` · 0 to 100 | `5` |  |
| `shift` | `num` · 0.01 to 100 | `8` |  |
| `denoise` | `num` · 0.01 to 1 | `null` |  |
| `loop` | `bool` | `false` |  |
| `weight_dtype` | `str` · `"default"`, `"fp8_e4m3fn"` | `"default"` |  |
| `engine` | `str` · `"ti2v"`, `"vace"`, `"vace14"`, `"a14b"` | `"ti2v"` |  |
| `strength` | `num` · 0 to 1000 | `null` |  |
| `grain_patches` | `list` | `null` | Approved [x,y,width,height] rectangles at least 16x16 on the first fitted guide. See grain.json for spectral joins. |
| `grain_correlation` | `num` · 0 to 1 | `null` | With grain_patches, 0 draws fresh grain per frame (default), 1 holds one field. |

## Outputs

Primary file `frames.json` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `frames.json` | `sequence` | Yes |
| `frames` | `directory` | Yes |
| `wrap.json` | `json` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `unique_loop_ends` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL` |
| Nodes | `UNETLoader`, `CLIPLoader`, `VAELoader`, `CLIPTextEncode`, `ModelSamplingSD3`, `LoadImage`, `ImageBatch`, `ImageCrop`, `ImageToMask`, `KSampler`, `VAEDecode`, `SaveAnimatedPNG` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| Unknown | Unknown | Unknown | Unknown |

Models wan

## Review

Check wrap, transitions into locked frames, motion and guide bleed at the requested fps.

Use `./art describe guidedvideo --full` for integrity overrides.

## Results

- On a 16 GB card, 33 frames take about 1–2 minutes with ti2v at full size (1280 x 704) or a14b at 640 x 352 (~13.5–14.1 GB VRAM). On an 8 GB card, ti2v takes about 1.5 minutes at size small and 3.5 minutes at full.

## Known issues

- Below 832 x 480, output can break into blocks and brightness can drift.
- On ti2v, loop:true often leaves the subject nearly motionless, and slow camera moves can stall (use engine a14b for camera moves).
- Masked VACE edits can show a pale oval boundary, faint halos or dark streaks; TI2V can introduce coloured blocks on complex scenes.
- Fast pose changes can add extra limbs or distort faces before the closing key.
