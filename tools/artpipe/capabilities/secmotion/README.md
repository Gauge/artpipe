# secmotion

Bake two-bone IK, foot locks, spring chains and settling into reusable 2D clips.

Solve analytic 2D two-bone IK, stance foot locks, damped angular spring chains and second-order overshoot settling into baked 2D clips.
Supply bones inline or via an input rig JSON; loop mode pre-rolls springs and settling across warmup_cycles for seamless wraps.
Optional max_foot_skate_px and max_loop_seam_px enforce hard acceptance bounds on planted feet and loop continuity.
Outputs emit clip.json (including animate-compatible parts keyframes), a contact strip preview.png and animated preview.webp.

## Example brief

```json
{"goal": "secmotion", "count": 16, "fps": 24, "bones": [{"name": "root", "at": [128, 104], "length": 28, "angle": 90, "keys": [{"frame": 0, "y": 0}, {"frame": 8, "y": 10}]}, {"name": "thigh", "parent": "root", "at": [28, 0], "length": 44, "angle": 20}, {"name": "shin", "parent": "thigh", "at": [44, 0], "length": 44, "angle": -20}], "ik_chains": [{"name": "leg", "upper": "thigh", "lower": "shin", "bend": 1, "target_keys": [{"frame": 0, "x": 110, "y": 210}, {"frame": 8, "x": 146, "y": 210}, {"frame": 12, "x": 130, "y": 182}]}], "foot_locks": [{"name": "stance", "chain": "leg", "ground_y": 210, "lock_frames": [[0, 7]], "blend_frames": 2}], "springs": [{"name": "cape", "parent": "root", "attach": [4, 0], "links": 4, "link_length": 18, "rest_angle": 115, "stiffness": 180, "damping": 12, "gravity": 220}]}
```

## Options

See `./art describe secmotion --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `secmotion` or `rig2d` | Optional | Optional external 2D rig/clip JSON defining bones and secondary-motion constraints. Supply input or a nonempty bones list. |
| `name` | `str` | `"clip"` | Baked clip identifier. |
| `count` | `int` · 2 to 512 | `24` | Number of baked frames. |
| `fps` | `num` · 1 to 240 | `24` | Playback frame rate. |
| `loop` | `bool` | `true` | Wrap keyframes and pre-roll dynamics for seamless looping. |
| `warmup_cycles` | `int` · 0 to 16 | `3` | Pre-roll cycles for spring and settling convergence on loops. |
| `substeps` | `int` · 1 to 32 | `4` | Physics integration substeps per frame. |
| `canvas_size` | `list` | `[256, 256]` | Preview [width,height] integers in 32..2048 pixels. |
| `bones` | `list` | `null` | Nonempty list of hierarchical 2D bones [{name,parent?,at,length (>0),angle?,keys?,ease? (smooth\|linear\|hold)}]. |
| `ik_chains` | `list` | `null` | Two-bone IK solvers [{name,upper,lower,bend? (-1\|1),weight? (0..1),softness?,target_keys (nonempty),ease?}]. |
| `foot_locks` | `list` | `null` | Ground contact locks [{name,chain,ground_y,lock_frames (nonempty [[start,end],...]),blend_frames?,pin_x?}]. |
| `springs` | `list` | `null` | Damped spring chains [{name,parent,attach?,links (1..32),link_length (>0),rest_angle?,stiffness?,damping?,gravity?,wind?,inertia?,max_angle_deg?}]. |
| `settling` | `list` | `null` | Second-order overshoot/settle filters [{bone,channel? (angle\|x\|y),frequency? (>0),damping_ratio? (>0),response?}]. |
| `max_foot_skate_px` | `num` · at least 0 | `null` | Optional maximum allowed effector displacement during locked stance frames. |
| `max_loop_seam_px` | `num` · at least 0 | `null` | Optional maximum allowed joint position discontinuity across loop wrap. |

## Outputs

Primary file `clip.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `clip.json` | `secmotion` | Yes |
| `preview.png` | `image` | Yes |
| `preview.webp` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `finite_poses` | Structural |
| `foot_skate` | <= `max_foot_skate_px` |
| `loop_seam` | <= `max_loop_seam_px` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 128 | 4 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Play preview.webp at 1x speed and inspect preview.png for knee flips, foot skate during locks, spring lag and loop wrap.

Use `./art describe secmotion --full` for integrity overrides.

## Results

- 3/3 showcase examples marked `works` and 0 marked `limitation` on 2026-12-16 (`output/showcase/secmotion/showcase.json`).
