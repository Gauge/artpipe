# videodepth

Extract registered relative depth and tangent normals from PNG clips.

Use a directory of equal-sized PNGs or @clip/frames from vid2sheet. Resolution must be a multiple of 14.
The default vda_small looks at 32 frames together and needs no ComfyUI. It takes the card when enough of it is free, else the processor. clip.json names the device and, after a change to the processor, the reason. engine=da3 uses ComfyUI. `./art doctor` on your job names the install command.
Keep vda_small when the depth moves something, as in parallax or relighting. On 8 clips of 12 frames it flickered 0.3 % of the depth range, DA3 2.4 %. DA3 changed sky, white paper and blurred backdrops between frames and lost a drawn penguin. Take DA3 for close subjects before a plain wall when ComfyUI is running anyway.
Depth uses white for near, scaled once per clip from the visible pixels, so a cutout uses the whole range. DA3 frames are matched to the frame before, which stops brightness pumping. An approach of the whole subject to the camera is lost by this. Use @asset/depth/0000.png for a parallax view.
Normal frames use the litsprite OpenGL convention. Original alpha is retained. No metric scale or cyclic constraint.

## Example brief

```json
{"goal": "videodepth", "input": "$frames", "resolution": 280}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe videodepth --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `directory` | Required |  |
| `engine` | `str` · `"da3"`, `"vda_small"` | `"vda_small"` | vda_small is Video Depth Anything Small (116 MB, Apache-2.0, steady over time; needs torch, torchvision, einops, tqdm, safetensors and video.lock.json). da3 runs in ComfyUI with depth weights (1280 MiB VRAM) and flickers more. |
| `resolution` | `int` · 140 to 2520 | `518` | Must be a multiple of 14. |
| `device` | `str` · `"auto"`, `"cuda"`, `"cpu"` | `"auto"` | For vda_small only (non-auto values are rejected for da3). auto takes the card when enough of it is free, else the processor, which needs about a minute or two for each 22 frames. |
| `multiview` | `bool` | `false` | DA3 only (2–24 frames; rejected with explicit engine=vda_small, auto-selects da3 when engine is omitted). |
| `stability` | `num` · 0 to 1 | `0` | Lit sprite optical-flow smoothing amount. |
| `relief` | `num` · 0 to 4 | `0.5` | Depth of the subject for the normals, as a part of its shorter side. 0 gives flat normals. |

## Outputs

Primary file `clip.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `clip.json` | `json` | Yes |
| `depth` | `directory` | Yes |
| `normal` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 4250 | 6144 | 2 | 26 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |
| nvidia | cuda | 8 | sm_86 | No |

Models depth

## Review

Play normals and depth at source speed. Check silhouettes and the last-to-first transition.

Use `./art describe videodepth --full` for integrity overrides.
