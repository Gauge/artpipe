# videoupscale

Enlarge a clip with Real-ESRGAN and motion-aligned detail.

Use MP4, WebM, artpipe frames.json or up to 240 naturally sorted PNGs. Video is sampled at its average FPS or at fps. A PNG folder uses playback.json or 24 fps.
The pinned Real-ESRGAN x4plus (BSD-3-Clause) is anchored to each source frame. Flow blends only the fine detail where colour and round-trip motion agree.
Use @id for MP4 and @id/frames or @id/frames.json for straight-alpha PNGs. MP4 composites transparency on black and pads odd dimensions.
MP4 preserves source audio streams by copying their encoded packets. PNG-only inputs have no audio.

## Example brief

```json
{"goal": "videoupscale", "input": "$clip"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe videoupscale --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `video` or `sequence` or `directory` | Required |  |
| `scale` | `int` · 2 to 4 | `2` |  |
| `fps` | `num` · 1 to 120 | `null` |  |
| `stability` | `num` · 0 to 1 | `0.45` |  |
| `frame_batch` | `int` · 1 to 4 | `1` | Enlarge this many frames in one GPU ticket. Larger batches use more memory. |

## Outputs

Primary file `video.mp4` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `video.mp4` | `video` | Yes |
| `frames.json` | `sequence` | Yes |
| `frames` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |
| Commands | `ffmpeg`, `ffprobe` |
| Nodes | `LoadImage`, `UpscaleModelLoader`, `ImageUpscaleWithModel`, `ImageScale`, `SaveImage`, `ImageBatch`, `ImageCrop`, `SaveAnimatedPNG` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 4096 | 4096 | Unknown | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 8 | sm_86 | No |

Models upscale

## Review

Compare at source playback speed and output size. Watch for fine lines shimmering, double edges and scene-cut bleed.

Use `./art describe videoupscale --full` for integrity overrides.

## Results

- Three default runs on an 8 GB card (seed 17) enlarged 13–16 frames in 12–33 s. Highest sampled device memory was 2706 MiB.

## Known issues

- Fast motion, repeated patterns, fine compression noise and hard cuts can defeat matching. Stability has no loop closure pass.
- Source sides must be 8–2048 px and output is limited to 4096 px per side and 8.85 MP. Process longer clips in sections.
- Output uses constant frame rate and omits HDR metadata.
- The live bounce and performer clips retained some stair steps and edge halos already present in the sources.
