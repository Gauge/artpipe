# splatgen

Turn one picture of an object into a Gaussian splat you can view from all sides.

Give one picture with the whole object in it. TripoSplat builds the splat, including the sides the picture does not show; those are guesses, so a hidden face may come out plain. A plain picture from slightly above works best. `object.ply` is a standard Gaussian PLY for splat viewers. It is not a mesh: use `mesh` for anything that is edited, rigged or lit in a game. The file has its Y axis pointing down, so pass `"up":"-y"` when `splat` packs it with a collision box. The model sees the subject on black: when part of its outline is nearly black, such as a tyre, the step lifts the dark tones for the model and gives the splat its own colours back (`lifted` in `splatgen.json`). Three pictures (a potted plant, a creature seen from behind, a lizard on a green card) all held together from every side. The step peaked at about 4 GB of video memory and took about 35 seconds from a cold start on the desktop.

## Example brief

```json
{"goal": "splatgen", "input": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe splatgen --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | One object, whole in the picture. Its transparency is used; otherwise the background is removed. |
| `gaussians` | `int` · 32768 to 262144 | `262144` | Number of splats, a multiple of 32. Fewer make a smaller, coarser file. |

## Outputs

Primary file `object.ply` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `object.ply` | `splat` | Yes |
| `preview.webp` | `animation` | Yes |
| `splatgen.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `scipy` |
| Nodes | `LoadImage`, `InvertMask`, `LoadBackgroundRemovalModel`, `RemoveBackground`, `JoinImageWithAlpha`, `SaveImage`, `TripoSplatPreprocessImage`, `TripoSplatConditioning`, `CLIPVisionLoader`, `VAELoader`, `UNETLoader`, `KSampler`, `VAEDecodeTripoSplat`, `SplatToFile3D`, `SaveGLB` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 6000 | 8000 | 32 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Look at preview.webp from all sides, the back most of all: it is a guess.

Use `./art describe splatgen --full` for integrity overrides.
