# turn3d

Turn a flat-lit figure, or its head, a little left, right, up or down in 3D while it keeps its painted look. Writes frames and a mesh with yaw and pitch sliders.

A turn can be seen from about 15 degrees of yaw. A figure in one piece holds up to 25 degrees; from about 35 the face crowds against the far edge and the near side is stretched. A head that turns in front of loose hair shows made-up paint from about 15 degrees. Pitch holds to about 10. Angles up to 45 and 30 are drawn. Hidden paint comes from the bundle's layers where they have it, otherwise from the part's nearby colour, so run layerfill first with a reach of at least uncovered_px. Between angles the mesh sliders go with sin(angle) / sin(range); yaw_pitch is the product of the other two and matters only when both turn. mesh.error_px in turn.json is the largest slider error in pixels. Loose hairs and whiskers that the part masks miss stay behind. Where the picture cuts the figure off, the frames continue it past that edge, so no backdrop shows there. The mesh ends at the edge. No GPU: depth is estimated with Depth Anything V2 Small (Apache-2.0) on the CPU.

## Example brief

```json
{"goal": "turn3d", "bundle": "$bundle", "parts": "$parts", "turn": "head", "path": {"yaw": 15, "pitch": 5, "camera": 2}}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe turn3d --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `bundle` | `json` or `directory` | Required | A flat-lit folder's flatlit.json (from light_split). |
| `parts` | `layerelements` | Optional | elements.json of partsplit for the same picture, with its tree.json beside it. Whole parts with joints turn better than the bundle's own layers. Unset: the figure's layers in the bundle are the parts. |
| `depth` | `image` | Optional | Depth picture of the whole canvas, larger = nearer. Unset: estimated on the CPU. |
| `angles` | `list` | `null` | Poses to draw, each [yaw, pitch] in degrees or [yaw, pitch, camera_yaw, camera_pitch]. Yaw > 0 turns towards the viewer's right, pitch > 0 looks down. Give angles or path. |
| `path` | `object` | `null` | A looping clip: {yaw: 20, pitch: 5, camera: 2, seconds: 4, fps: 24}, the values being the defaults and the widest angles. camera moves the viewpoint a little around the whole scene and adds to the turn. |
| `turn` | `str` | `"all"` | "all" for the whole figure, or the part that turns, for example "head" (several with commas). What hangs from it (tree.json) goes along. |
| `follow` | `num` · 0 to 1 | `0.3` | With turn set to parts: the share of the yaw the rest of the figure takes; half of that for pitch. |
| `relight` | `bool` | `true` | Keep the light fixed while the surface turns. |
| `light` | `list` | `null` | Direction [x, y, z] toward a fixed light (x right, y up, z toward the viewer). Unset: the bundle's own light. |
| `order` | `list` | `null` | All part names, back to front. Unset: from the layers, or judged from the surface with parts. |
| `figure` | `str` | `null` | The figure's group in the bundle; needed when there are several. |
| `mesh` | `bool` | `true` | Also write mesh/turn.glb (Godot: morph targets yaw, pitch, yaw_pitch) and mesh/mesh.json (3 x 3 keyforms for Live2D-like tools). |

## Outputs

Primary file `preview.png` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `preview.png` | `image` | Yes |
| `frames` | `directory` | Yes |
| `turn.json` | `json` | Yes |
| `mesh` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 4096 | 512 | 60 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Play the frames, do not only look at stills. Check the eyes, the outline, and what opens beside the face, under the chin and behind the figure. turn.json uncovered_px lists how many pixels each turn opens behind each part.

Use `./art describe turn3d --full` for integrity overrides.
