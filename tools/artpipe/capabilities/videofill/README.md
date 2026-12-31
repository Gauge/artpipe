# videofill

Fill moving video masks and extend the canvas with Wan VACE 1.3B.

Use MP4, WebM, artpipe frames.json or up to 49 naturally sorted PNGs. For mask_input, use one PNG, a folder of per-frame PNGs, or @seg/tracks.json from segment with track=true. Select a named track with part, or use parts to combine the object, thin attachments and shadow. Use the same frame order, dimensions and FPS as the tracking input.
Set pad to extend the frame, prompt to describe replacement content, or combine both with masks. Edits stay inside the grown mask or added pixels unless grow_shadow=true enables the fixed-shot extension described below. For removal, cover the object, its full shadow and reflection with one wide shape. A tight round mask over a remaining shadow can make VACE generate the object again. The PNGs retain the source exactly outside the effective edit.
The installed Wan 2.1 VACE 1.3B is Apache-2.0. Use @id for MP4 or @id/frames for RGBA PNGs.
MP4 preserves source audio streams by copying their encoded packets. PNG-only inputs have no audio.
The painted part takes the brightness and colour of the film along the border. fill.json reports the border at every frame of a masked edit and changes over time in the painted part. With reuse_background it also measures the largest local luma jump against nearby unedited source and looks for a one-frame reversal. A fixed-shot fill warns by frame and box when that reversal is large. For background removal it also reports possible gaps in straight edges that continue on both sides of the mask. Long gaps in at least half the frames trigger a retry or a draft warning about unresolved background structure. Review the draft for anything the model added. With reuse_background enabled for removal, dark holes on light backgrounds and likely remnants of the tracked object trigger retries. The foreground check compares distinctive colours inside the original mask with the surrounding scene. It warns about likely remnants in the final clip. It can miss objects that match the background or change appearance. On a fixed shot, reuse_background copies pixels only where at least three clean views agree beyond the mask margin. It adjusts their colour to the frame's exposure, keeps their alpha and fills isolated pinholes from nearby recorded pixels. Exact agreement can recover pixels where the margin excludes some clear views. Only the remaining mask goes to VACE. When the tracked outline frees reliable views inside a wide rectangle, a fixed removal can use it with a small fringe inside the rectangle. A visible brightness or colour difference against the recorded floor, or a new flash, keeps the wider edit. The comparison allows for ordinary grain. If the outline leaves a sizable area with no clear floor view, fill.json locates those pixels by frame and box. For a removal that can use recorded pixels throughout, engine=cpu runs without a card or WAN weights and stops if any edit still needs VACE. On a fixed removal with a recovered floor, the opt-in grow_shadow=true can change pixels outside the given edit where a connected shadow moves with the subject. It uses the recorded floor with a soft edge and never sends the extension to VACE. A second dark object that enters the moving shadow can be erased with it: leave grow_shadow off in that case and mask the shadow yourself. The default grow_shadow=false keeps the given edit boundary after grow. fill.json lists the added pixel count per frame in shadow_growth_pixels. It skips this fixed-shot reuse when it detects camera motion, moving texture or substantial changes in light, or lacks a stable exposure reference. With follow_camera, registered reuse remains available for camera motion. Include the full soft shadow in the supplied edit if it does not move, extends farther than the automatic search, or never reveals clean ground. The report records how much came from other frames. On a fixed shot with a separate shadow track, the report also locates dark traces against background exposed in other frames. It uses untouched parts of the picture to account for changes in exposure. The fill can generate a shadow again even when its whole track is inside the edit. If the dark hole persists on a plain surface, a smooth fill from the surrounding picture can replace it. The result names the method and any remaining model problems.
For a fixed, opaque removal, try engine=still with reuse_background=true when the missing area can be generated once. Both Klein and VACE must be installed. It generates only the unreliable part plus a small overlap for matching, then keeps the recorded pixels and adjusts the one still to each frame’s exposure. Visible joins, broken straight lines, moving cameras, reflections and unstable lighting or texture refuse the still and use VACE. The border check also runs on the assembled frames, and fill.json records the first frame that refused the still. A static floor with a broad smooth gradient can also fail the still join check and use VACE. An object that never moves can hide too much structure for one still to pass. Set engine=vace to skip the still attempt. fill.json names the method and records the still decision under still. With grow_shadow=true, the still way may use separately confirmed clean views across a wider soft band on a moving shadow. Generated pixels never extend past the mask.

## Example brief

```json
{"goal": "videofill", "input": "$clip", "mask_input": "$mask", "reuse_background": true, "grow_shadow": true, "prompt": "The surrounding floor and its texture continue beneath the edit in even light."}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe videofill --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `video` or `sequence` or `directory` | Required |  |
| `mask_input` | `image` or `directory` or `json` | Optional | White or nontransparent edits. Use one PNG, aligned PNGs, or segment tracks.json. |
| `engine` | `str` · `"auto"`, `"vace"`, `"cpu"`, `"still"` | `"auto"` | Auto and vace generate any unrecovered area with VACE. CPU stops if any area must be generated. Still tries one Klein picture for a fixed removal and falls back to VACE if its checks refuse. CPU and still need a mask and reuse_background without padding. |
| `part` | `str` | `null` |  |
| `parts` | `list` | `null` | Combine these named tracks per frame. For fixed-shot reuse, the guarded outline can replace the rectangle when it gives more reliable recorded background and keeps visible details covered and avoids new flashes. Keep the combined outline if a rectangle would cover more than three quarters of the source picture in any frame. Name the cast track shadow to check it against the subject and use the shadow finder if needed. |
| `pad` | `list` | `[0, 0, 0, 0]` | Additional pixels [left, top, right, bottom]. |
| `prompt` | `str` | `"The surrounding scene continues naturally with consistent color, texture and motion."` |  |
| `fps` | `num` · 1 to 120 | `null` |  |
| `grow` | `int` · 0 to 32 | `4` | Dilate the edit mask by this many source pixels. |
| `reuse_background` | `bool` | `false` | For removal, reuse exposed background where clean views agree. With follow_camera, register moving views before reuse. |
| `grow_shadow` | `bool` | `false` | Set true with reuse_background on a fixed shot to extend the mask over nearby moving shade when clean pixels are available. |
| `follow_camera` | `bool` | `true` | Borrow pixels revealed by the camera for outpainting and for masked removal with reuse_background. |
| `fail_on_dark_patch` | `bool` | `false` | Stop with an error instead of continuing when VACE leaves an unexpected dark patch and no smooth fallback passes. |
| `retries` | `int` · 0 to 4 | `1` | More seeds to try for motion artifacts, dark holes, visible remains of the tracked object or long breaks in the background. Each costs a full run. |
| `work_side` | `int` · `256`, `320`, `384`, `448`, `512`, `640`, `768`, `832` | `832` | Longest side while drawing. VACE was trained at 832 x 480. |
| `steps` | `int` · 1 to 40 | `16` |  |

## Outputs

Primary file `video.mp4` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `video.mp4` | `video` | Yes |
| `fill.json` | `json` | No |
| `frames.json` | `sequence` | Yes |
| `frames` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |
| Commands | `ffmpeg`, `ffprobe` |
| Nodes | `UNETLoader`, `CLIPLoader`, `VAELoader`, `CLIPTextEncode`, `ModelSamplingSD3`, `LoadImage`, `ImageBatch`, `ImageCrop`, `ImageToMask`, `WanVaceToVideo`, `KSampler`, `TrimVideoLatent`, `VAEDecode`, `SaveAnimatedPNG` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 7680 | 14336 | Unknown | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 8 | sm_86 | No |

Models wan

## Review

Play the clip at source speed and check the mask boundary, replacement continuity and padded edges. Look for things in the painted part that do not belong to the scene: the check sees only what changes over time.

Use `./art describe videofill --full` for integrity overrides.

## Results

- At default work_side (832), a 15-frame edit takes about 25–40 s on a 16 GB card and 75–105 s on an 8 GB card (up to ~7.8 GB VRAM on 8 GB, ~14 GB cached on 16 GB). A 49-frame clip on an 8 GB card takes about 8 minutes at work_side 832, or about 2 minutes at 512.

## Known issues

- Up to 49 frames and 1024 px per output side; long shots need manual splits and matching across splits is not enforced.
- At work_side 384, filled regions can turn into blocks of wrong colour. Use 832 (or 512 on 8 GB cards when speed matters).
- Sharp textures, thin structures, moving shadows and fast motion can leave pale joins, soft patches, uneven lines, dark plates or ghost shadows.
- An invented object that stays still across the whole clip, or a brief faint line, can pass temporal checks.
- The MP4 is constant frame rate, flattened onto black, padded to even sides and omits HDR metadata.
