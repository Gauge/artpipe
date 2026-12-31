# mocap

Track one performer with MediaPipe Pose and animate a skinned humanoid GLB.

Install with `./art install mocap`. Bind video and rig slots in workflows/artpipe/mocap.json. Center a single upright person filling a square crop. Input MP4 or WebM, rig from humanoid or map role names (hips, spine, upperarm.l, lowerarm.l, hand.l, upperleg.l, lowerleg.l, foot.l and .r equivalents) to glTF joints. Sample at fps up to max_frames. Low-confidence frames interpolate. When the picture ends below the hips, the legs keep their rest pose and motionqa.json warns legs_unseen. Optional symmetric smoothing suppresses jitter without delaying the performance. End poses stay fixed. Tracks use MediaPipe indices 0–32, hip-relative metres, +Y up and +Z toward camera. In-place swing retargeting omits twist and root travel. Warnings mark near-floor ankle displacement and joint second differences exceeding skate_m and jitter_m per sample.
Use contacts such as [{"joint":"foot.l","start":2,"end":8,"blend":1}]. Use actual rig names and zero-based output frames. The joint and its two immediate parents must be below hips. Hold the first position and orientation or supply a fixed target [x,y,z] in glTF world metres. Blend adds transition frames outside the interval. The solve may translate hips for reach. motionqa.json includes before and after errors, horizontal slip, peak second differences and rotation steps. Inspect transitions and residuals, especially for competing goals. See docs/artpipe/SPACE.md.

## Example brief

```json
{"goal": "mocap", "input": "$video", "rig": "$rig", "fps": 8, "max_frames": 16}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe mocap --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `video` | Required |  |
| `rig` | `glb` | Required |  |
| `fps` | `int` · 1 to 120 | `12` |  |
| `start` | `num` · at least 0 | `0` |  |
| `end` | `num` · at least 0 | `null` |  |
| `max_frames` | `int` · at least 2 | `240` |  |
| `mapping` | `object` | `{}` |  |
| `confidence` | `num` · 0 to 1 | `0.5` |  |
| `smoothing` | `num` · ≥ 0, < 1 | `0` |  |
| `skate_m` | `num` · at least 0 | `0.025` |  |
| `jitter_m` | `num` · at least 0 | `0.05` |  |
| `size` | `int` · 8 to 4096 | `192` |  |
| `samples` | `int` · at least 1 | `4` |  |
| `contacts` | `list` | `[]` | Hold joint origins over inclusive output frames. Each entry has joint, start, end and optional target and blend. |

## Outputs

Primary file `animated.glb` via `blender+onnx`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `animated.glb` | `glb` | Yes |
| `tracks.json` | `json` | Yes |
| `preview.webp` | `image` | Yes |
| `motionqa.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `onnxruntime` |
| Commands | `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2048 | 8 | 20 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

Models mediapipe-pose

## Review

Inspect missing frames, feet, depth ambiguity and limb flips at playback speed.

Use `./art describe mocap --full` for integrity overrides.

## Known issues

- Small, stylized or occluded footage produces jittery hands, sliding feet and stiff unanchored limbs.
- Contact repair and smoothing do not fix poorly bound chest or shoulder panels on the target rig; fix skinning or use motionlayer attachments.
